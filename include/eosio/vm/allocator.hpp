#pragma once

#include <eosio/vm/constants.hpp>
#include <eosio/vm/exceptions.hpp>
#include <eosio/vm/span.hpp>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

// Defined in AddressSanitizer builds, which must be told when execution moves to another stack.
#if defined(__SANITIZE_ADDRESS__)
#define EOS_VM_ASAN_FIBERS 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define EOS_VM_ASAN_FIBERS 1
#endif
#endif
#ifdef EOS_VM_ASAN_FIBERS
#include <sanitizer/common_interface_defs.h>
#endif

namespace eosio { namespace vm {
   class bounded_allocator {
    public:
      bounded_allocator(size_t size) {
         mem_size = size;
         raw      = std::unique_ptr<uint8_t[]>(new uint8_t[mem_size]);
      }
      template <typename T>
      T* alloc(size_t size = 1) {
         EOS_VM_ASSERT((sizeof(T) * size) + index <= mem_size, wasm_bad_alloc, "wasm failed to allocate native");
         T* ret = (T*)(raw.get() + index);
         index += sizeof(T) * size;
         return ret;
      }

      template <typename T>
      void reclaim(const T* ptr, size_t size=0) { /* noop for now */ }

      void free() {
         EOS_VM_ASSERT(index > 0, wasm_double_free, "double free");
         index = 0;
      }
      void                       reset() { index = 0; }
      size_t                     mem_size;
      std::unique_ptr<uint8_t[]> raw;
      size_t                     index = 0;
   };

   // Conditionally allocates a new stack leaving enough room
   // for host function and signal handler execution.  If
   // the required stack size is small enough to fit in the
   // regular program stack, does nothing and returns nullptr.
   class stack_allocator {
    public:
      explicit stack_allocator(std::size_t min_size) {
         if(min_size > 4*1024*1024) {
            std::size_t pagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
            _size = ((min_size + pagesize - 1) & ~(pagesize - 1)) + 4*1024*1024;
            int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef MAP_STACK
            flags |= MAP_STACK;
#endif
            _ptr = ::mmap(nullptr, _size, PROT_READ | PROT_WRITE, flags, -1, 0);
         }
      }
      ~stack_allocator() {
         if(_ptr) {
            ::munmap(_ptr, _size);
         }
      }
      void* top() const {
         if(_ptr) {
            return static_cast<char*>(_ptr) + _size;
         } else {
            return nullptr;
         }
      }

      /// Runs `f` on this stack when one was mapped, otherwise on the caller's stack.
      ///
      /// An exception `f` throws is rethrown on the caller's stack. A `siglongjmp` out of `f` must target a
      /// `sigsetjmp` called inside `f`: glibc's fortified longjmp (`_FORTIFY_SOURCE`) aborts with "longjmp causes
      /// uninitialized stack frame" on a jump to a lower stack pointer, which is what a jump from this mapping back
      /// to a thread stack placed below it is.
      ///
      /// Only the x86_64 JIT maps a stack; elsewhere `_ptr` is always null and `f` runs on the caller's stack.
      template <typename F>
      void run(F&& f) {
#ifdef __x86_64__
         if (_ptr) {
            // The switch carries no unwind information, so nothing may propagate through it.
            std::exception_ptr error;
            auto guarded = [&]() noexcept {
               try { f(); } catch (...) { error = std::current_exception(); }
            };
#ifdef EOS_VM_ASAN_FIBERS
            // AddressSanitizer tracks one stack per thread. Unless told about the switch, it measures a siglongjmp
            // made on this stack against the caller's stack bounds, skips its cleanup ("ASan is ignoring requested
            // __asan_handle_no_return") and leaves the redzones of the frames jumped over poisoned, which later
            // reports as a false stack-buffer-overflow. Every siglongjmp out of `f` lands on this stack, so the
            // switch is entered and left exactly once per call.
            struct call {
               decltype(guarded)& g;
               const void* caller_bottom = nullptr;
               std::size_t caller_size   = 0;
            } c{guarded};
            void* caller_fake_stack = nullptr;
            __sanitizer_start_switch_fiber(&caller_fake_stack, _ptr, _size);
            call_on_stack(static_cast<char*>(top()) - saved_sp_slot_size, [](void* data) {
               auto& c = *static_cast<call*>(data);
               __sanitizer_finish_switch_fiber(nullptr, &c.caller_bottom, &c.caller_size);
               c.g();
               __sanitizer_start_switch_fiber(nullptr, c.caller_bottom, c.caller_size);
            }, &c);
            __sanitizer_finish_switch_fiber(caller_fake_stack, nullptr, nullptr);
#else
            call_on_stack(static_cast<char*>(top()) - saved_sp_slot_size,
                          [](void* data) { (*static_cast<decltype(guarded)*>(data))(); }, &guarded);
#endif
            if (error)
               std::rethrow_exception(std::move(error));
            return;
         }
#endif
         f();
      }
   private:
#ifdef __x86_64__
      /// Bytes kept at the top of the stack for the caller's stack pointer; a multiple of the ABI stack alignment.
      static constexpr std::ptrdiff_t saved_sp_slot_size = 16;

      /// Calls `fn(data)` with the stack pointer at `new_sp`, then returns on the caller's stack.
      /// `new_sp` is 16-byte aligned and its slot holds the caller's stack pointer during the call.
      [[gnu::noinline]] static void call_on_stack(void* new_sp, void (*fn)(void*), void* data) {
         asm volatile("mov %%rsp, (%[new_sp]); "
                      "mov %[new_sp], %%rsp; "
                      "callq *%[fn]; "
                      "mov (%%rsp), %%rsp; "      /* fn returns with rsp back at new_sp */
                      : [fn] "+a"(fn), "+D"(data) /* inputs the call may clobber */
                      : [new_sp] "r"(new_sp)
                      : "memory", "cc", "rcx", "rdx", "rsi", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2", "xmm3",
                        "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
                        "xmm15", "mm0", "mm1", "mm2", "mm3", "mm4", "mm5", "mm6", "mm7", "st", "st(1)", "st(2)",
                        "st(3)", "st(4)", "st(5)", "st(6)", "st(7)");
      }
#endif
      void* _ptr = nullptr;
      std::size_t _size;
   };

   class contiguous_allocator {
      public:
         template<std::size_t align_amt>
         static constexpr size_t align_offset(size_t offset) { return (offset + align_amt - 1) & ~(align_amt - 1); }

         static std::size_t align_to_page(std::size_t offset) {
            std::size_t pagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
            return (offset + pagesize - 1) & ~(pagesize - 1);
         }

         contiguous_allocator(size_t size) {
            _size = align_to_page(size);
            _base = (char*)mmap(NULL, _size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            EOS_VM_ASSERT(_base != MAP_FAILED, wasm_bad_alloc, "mmap failed.");
         }
         ~contiguous_allocator() { munmap(_base, align_to_page(_size)); }

         template <typename T>
         T* alloc(size_t size = 0) {
            _offset = align_offset<alignof(T)>(_offset);
            size_t aligned = (sizeof(T) * size) + _offset;
            if (aligned > _size) {
               size_t new_size = align_to_page(aligned);
               char* new_base = (char*)mmap(NULL, new_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
               EOS_VM_ASSERT(new_base != MAP_FAILED, wasm_bad_alloc, "mmap failed.");
               memcpy(new_base, _base, _size);
               munmap(_base, _size);
               _size = new_size;
               _base = new_base;
            }
            T* ptr = (T*)(_base + _offset);
            _offset = aligned;
            return ptr;
         }
         template <typename T>
         void reclaim(const T* ptr, size_t size=0) { /* noop for now */ }
         void free() { /* noop for now */ }

      private:
         size_t _offset = 0;
         size_t _size   = 0;
         char*  _base;
   };

   class jit_allocator {
       static constexpr std::size_t segment_size = std::size_t{1024u} * 1024u * 1024u;
   public:
      // allocates page aligned memory with executable permission
      void * alloc(std::size_t size) {
         std::lock_guard l{_mutex};
         size = round_to_page(size);
         auto best = free_blocks_by_size.lower_bound(size);
         if(best == free_blocks_by_size.end()) {
            best = allocate_segment(size);
         }
         if (best->first > size) {
            best = split_block(best, size);
         }
         transfer_node(free_blocks, allocated_blocks, best->second);
         best = transfer_node(free_blocks_by_size, allocated_blocks_by_size, *best);
         return best->second;
      }
      // ptr must be previously allocated by a call to alloc
      void free(void* ptr) noexcept {
         std::lock_guard l{_mutex};
         auto pos = transfer_node(allocated_blocks, free_blocks, ptr);
         transfer_node(allocated_blocks_by_size, free_blocks_by_size, {pos->second, pos->first});

         // merge the freed block with adjacent free blocks
         if(pos != free_blocks.begin()) {
            auto prev = pos;
            --prev;
            pos = maybe_consolidate_blocks(prev, pos);
         }
         auto next = pos;
         ++next;
         if (next != free_blocks.end()) {
            maybe_consolidate_blocks(pos, next);
         }
      }
      static jit_allocator& instance() {
         static jit_allocator the_jit_allocator;
         return the_jit_allocator;
      }
   private:
      struct segment {
         segment(void * base, std::size_t size) : base(base), size(size) {}
         segment(segment&& other) : base(other.base), size(other.size) {
            other.base = nullptr;
            other.size = 0;
         }
         segment& operator=(const segment& other) = delete;
         ~segment() {
            if(base) {
               ::munmap(base, size);
            }
         }
         void * base;
         std::size_t size;
      };
      using block = std::pair<std::size_t, void*>;
      struct by_size {
         using is_transparent = void;
         bool operator()(const block& lhs, const block& rhs) const {
            return lhs.first < rhs.first || (lhs.first == rhs.first && std::less<void*>{}(lhs.second, rhs.second));
         }
         bool operator()(const block& lhs, std::size_t rhs) const {
            return lhs.first < rhs;
         }
         bool operator()(std::size_t lhs, const block& rhs) const {
            return lhs < rhs.first;
         }
      };
      std::vector<segment> _segments;
      std::set<block, by_size> free_blocks_by_size;
      std::set<block, by_size> allocated_blocks_by_size;
      std::map<void*, std::size_t> free_blocks;
      std::map<void*, std::size_t> allocated_blocks;
      std::mutex _mutex;
      using blocks_by_size_t = std::set<block, by_size>;
      using blocks_t = std::map<void*, size_t>;

      // moves an element from one associative container to another
      // @pre key must be present in from, but not in to
      template<typename C>
      static typename C::iterator transfer_node(C& from, C& to, typename C::key_type key) noexcept {
         auto node = from.extract(key);
         assert(node);
         auto [pos, inserted, _] = to.insert(std::move(node));
         assert(inserted);
         return pos;
      }

      blocks_by_size_t::iterator allocate_segment(std::size_t min_size) {
         std::size_t size = std::max(min_size, segment_size);
         // To avoid additional memory mappings being created during permission changes of
         // from PROT_EXEC to PROT_READ | PROT_WRITE, and back to PROT_EXEC,
         // set permisions to PROT_READ | PROT_WRITE initially.
         // The permission will be changed to PROT_EXEC after executible code is copied.
         void* base = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
         EOS_VM_ASSERT(base != MAP_FAILED, wasm_bad_alloc, "failed to allocate jit segment");
         segment s{base, size};
         _segments.emplace_back(std::move(s));
         bool success = false;
         auto guard_1 = scope_guard{[&] { if(!success) { _segments.pop_back(); } }};
         auto pos2 = free_blocks_by_size.insert({size, base}).first;
         auto guard_2 = scope_guard{[&] { if(!success) { free_blocks_by_size.erase(pos2); }}};
         free_blocks.insert({base, size});
         success = true;
         return pos2;
      }

      blocks_by_size_t::iterator split_block(blocks_by_size_t::iterator pos, std::size_t size) {
         bool success = false;
         auto new1 = free_blocks_by_size.insert({size, pos->second}).first;
         auto guard1 = scope_guard{[&]{ if(!success) { free_blocks_by_size.erase(new1); } }};
         auto new2 = free_blocks_by_size.insert({pos->first - size, static_cast<char*>(pos->second) + size}).first;
         auto guard2 = scope_guard{[&]{ if(!success) { free_blocks_by_size.erase(new2); } }};
         free_blocks.insert({new2->second, new2->first});
         // the rest is nothrow
         free_blocks_by_size.erase(pos);
         free_blocks[new1->second] = new1->first;
         success = true;
         return new1;
      }

      blocks_t::iterator maybe_consolidate_blocks(blocks_t::iterator lhs, blocks_t::iterator rhs) noexcept {
         if(static_cast<char*>(lhs->first) + lhs->second == rhs->first) {
            // merge blocks in free_blocks_by_size
            auto node = free_blocks_by_size.extract({lhs->second, lhs->first});
            assert(node);
            node.value().first += rhs->second;
            free_blocks_by_size.insert(std::move(node));
            free_blocks_by_size.erase({rhs->second, rhs->first});
            // merge the blocks in free_blocks
            lhs->second += rhs->second;
            free_blocks.erase(rhs);
            return lhs;
         } else {
            return rhs;
         }
      }

      static std::size_t round_to_page(std::size_t offset) {
         std::size_t pagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
         return (offset + pagesize - 1) & ~(pagesize - 1);
      }
   };

   class growable_allocator {
    public:
      static constexpr size_t max_memory_size = 1024 * 1024 * 1024; // 1GB
      template<std::size_t align_amt>
      static constexpr size_t align_offset(size_t offset) { return (offset + align_amt - 1) & ~(align_amt - 1); }

      static std::size_t align_to_page(std::size_t offset) {
         std::size_t pagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
         assert(max_memory_size % page_size == 0);
         return (offset + pagesize - 1) & ~(pagesize - 1);
      }

      growable_allocator() {}

      // size in bytes
      explicit growable_allocator(size_t size) {
         EOS_VM_ASSERT(size <= max_memory_size, wasm_bad_alloc, "Too large initial memory size");
         use_default_memory();
      }

      void use_default_memory() {
         EOS_VM_ASSERT(_base == nullptr, wasm_bad_alloc, "default memory already allocated");

         // uses mmap for big memory allocation
         _base = (char*)mmap(NULL, max_memory_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
         EOS_VM_ASSERT(_base != MAP_FAILED, wasm_bad_alloc, "failed to mmap for default memory.");
         _capacity = max_memory_size;
      }

      // size in bytes
      void use_fixed_memory(size_t size) {
         EOS_VM_ASSERT(0 < size && size <= max_memory_size, wasm_bad_alloc, "Too large or 0 fixed memory size");
         EOS_VM_ASSERT(_base == nullptr, wasm_bad_alloc, "Fixed memory already allocated");

         _base = (char*)mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
         EOS_VM_ASSERT(_base != MAP_FAILED, wasm_bad_alloc, "mmap in use_fixed_memory failed.");
         _capacity = size;
      }

      ~growable_allocator() {
         if (_base != nullptr) {
            munmap(_base, _capacity);
         }
         if (_is_jit && _code_base) {
            jit_allocator::instance().free(_code_base);
         }
      }

      // TODO use Outcome library
      template <typename T>
      T* alloc(size_t size = 0) {
         static_assert(max_memory_size % alignof(T) == 0, "alignment must divide max_memory_size.");
         EOS_VM_ASSERT(_capacity % alignof(T) == 0, wasm_bad_alloc, "alignment must divide _capacity.");
         _offset = align_offset<alignof(T)>(_offset);
         // Evaluating the inequality in this form cannot cause integer overflow.
         // Once this assertion passes, the rest of the function is safe.
         EOS_VM_ASSERT ((_capacity - _offset) / sizeof(T) >= size, wasm_bad_alloc, "Allocated too much memory");
         size_t aligned = (sizeof(T) * size) + _offset;
         EOS_VM_ASSERT (aligned <= _capacity, wasm_bad_alloc, "Allocated too much memory after aligned");

         T* ptr  = (T*)(_base + _offset);
         _offset = aligned;
         if (_offset > _largest_offset) {
            _largest_offset = _offset;
         }
         return ptr;
      }

      void * start_code() {
         _offset = align_to_page(_offset);
         return _base + _offset;
      }
      template<bool IsJit>
      void end_code(void * code_base) {
         assert((char*)code_base >= _base);
         assert((char*)code_base <= (_base+_offset));
         _offset = align_to_page(_offset);
         _code_base = (char*)code_base;
         _code_size = _offset - ((char*)code_base - _base);
         if constexpr (IsJit) {
            auto & jit_alloc = jit_allocator::instance();
            void * executable_code = jit_alloc.alloc(_code_size);
            int err = mprotect(executable_code, _code_size, PROT_READ | PROT_WRITE);
            EOS_VM_ASSERT(err == 0, wasm_bad_alloc, "mprotect failed");
            std::memcpy(executable_code, _code_base, _code_size);
            _code_base = (char*)executable_code;
            enable_code(IsJit);
            _is_jit = true;
            _offset = (char*)code_base - _base;
         }
      }

      // Sets protection on code pages to allow them to be executed.
      void enable_code(bool is_jit) {
         mprotect(_code_base, _code_size, is_jit?PROT_EXEC:(PROT_READ|PROT_WRITE));
      }
      // Make code pages unexecutable so deadline timer can kill an
      // execution (in both JIT and Interpreter)
      void disable_code() {
         mprotect(_code_base, _code_size, PROT_NONE);
      }

      const void* get_code_start() const { return _code_base; }

      span<std::byte> get_code_span() const {return {(std::byte*)_code_base, _code_size};}

      /* different semantics than free,
       * the memory must be at the end of the most recently allocated block.
       */
      template <typename T>
      void reclaim(const T* ptr, size_t size=0) {
         EOS_VM_ASSERT( _offset / sizeof(T) >= size, wasm_bad_alloc, "reclaimed too much memory" );
         EOS_VM_ASSERT( size == 0 || (char*)(ptr + size) == (_base + _offset), wasm_bad_alloc, "reclaiming memory must be strictly LIFO");
         if ( size != 0 )
            _offset = ((char*)ptr - _base);
      }

      size_t largest_used_size() {
         return align_to_page(_largest_offset);
      }

      /*
       * Finalize the memory by unmapping any excess pages, this means that the allocator will no longer grow
       */
      void finalize() {
         if(_capacity != _offset) {
            std::size_t final_size = align_to_page(_offset);
            if (final_size < _capacity) { // final_size can grow to _capacity after align_to_page.
                                          // make sure no 0 size passed to munmap
               EOS_VM_ASSERT(munmap(_base + final_size, _capacity - final_size) == 0, wasm_bad_alloc, "failed to finalize growable_allocator");
               _capacity = _offset = final_size;
               if (final_size == 0) {
                  // _base became invalid after munmap if final_size is 0 so
                  // set it to nullptr to avoid being used
                  _base = nullptr;
               }
            }
         }
      }

      void free() { EOS_VM_ASSERT(false, wasm_bad_alloc, "unimplemented"); }

      void release_base_memory()
      {
         if (_base != nullptr) {
            EOS_VM_ASSERT(munmap(_base, _capacity) == 0, wasm_bad_alloc, "failed to release base memory");
            _base = nullptr;
         }
      }

      void reset() { _offset = 0; }

      size_t   _offset                = 0;
      size_t   _largest_offset        = 0;
      size_t   _capacity              = 0;
      char*    _base                  = nullptr;
      char*    _code_base             = nullptr;
      size_t   _code_size             = 0;
      bool     _is_jit                = false;
   };

   template <typename T>
   class fixed_stack_allocator {
    private:
      T*     raw      = nullptr;
      size_t max_size = 0;

    public:
      template <typename U>
      void free() {
         munmap(raw, max_memory);
      }
      fixed_stack_allocator(size_t max_size) : max_size(max_size) {
         raw = (T*)mmap(NULL, max_memory, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
         EOS_VM_ASSERT( raw != MAP_FAILED, wasm_bad_alloc, "mmap failed to alloca pages" );
         mprotect(raw, max_size * sizeof(T), PROT_READ | PROT_WRITE);
      }
      inline T* get_base_ptr() const { return raw; }
   };

   class wasm_allocator {
    private:
      char*   raw       = nullptr;
      int32_t page      = 0;

    public:
      template <typename T>
      void alloc(size_t size = 1 /*in pages*/) {
         if (size == 0) return;
         EOS_VM_ASSERT(page >= 0, wasm_bad_alloc, "require memory to allocate");
         EOS_VM_ASSERT(size + page <= max_pages, wasm_bad_alloc, "exceeded max number of pages");
         int err = mprotect(raw + (page_size * page), (page_size * size), PROT_READ | PROT_WRITE);
         EOS_VM_ASSERT(err == 0, wasm_bad_alloc, "mprotect failed");
         T* ptr    = (T*)(raw + (page_size * page));
         memset(ptr, 0, page_size * size);
         page += size;
      }
      template <typename T>
      void free(std::size_t size) {
         if (size == 0) return;
         EOS_VM_ASSERT(page >= 0, wasm_bad_alloc, "require memory to deallocate");
         EOS_VM_ASSERT(size <= static_cast<uint32_t>(page), wasm_bad_alloc, "freed too many pages");
         page -= size;
         int err = mprotect(raw + (page_size * page), (page_size * size), PROT_NONE);
         EOS_VM_ASSERT(err == 0, wasm_bad_alloc, "mprotect failed");
      }
      wasm_allocator() {
         std::size_t syspagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
         raw  = (char*)mmap(NULL, max_memory + 2*syspagesize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
         EOS_VM_ASSERT( raw != MAP_FAILED, wasm_bad_alloc, "mmap failed to alloca pages" );
         int err = mprotect(raw, syspagesize, PROT_READ);
         EOS_VM_ASSERT(err == 0, wasm_bad_alloc, "mprotect failed");
         raw += syspagesize;
         page = 0;
      }
      ~wasm_allocator() {
         std::size_t syspagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
         munmap(raw - syspagesize, max_memory + 2*syspagesize); // raw is never null after wasm_allocator is constructed
      }
      // Initializes the memory controlled by the allocator.
      //
      // \post get_current_page() == new_pages
      // \post all allocated pages are zero-filled.
      void reset(uint32_t new_pages) {
         if (page >= 0) {
            memset(raw, '\0', page_size * page); // zero the memory
         } else {
            std::size_t syspagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
            int err = mprotect(raw - syspagesize, syspagesize, PROT_READ);
            EOS_VM_ASSERT(err == 0, wasm_bad_alloc, "mprotect failed");
            page = 0;
         }
         if(new_pages > static_cast<uint32_t>(page)) {
            alloc<char>(new_pages - page);
         } else if(new_pages < static_cast<uint32_t>(page)) {
            free<char>(page - new_pages);
         }
      }

      // Signal no memory defined
      void reset() {
         if (page >= 0) {
            std::size_t syspagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
            memset(raw, '\0', page_size * page); // zero the memory
            int err = mprotect(raw - syspagesize, page_size * page + syspagesize, PROT_NONE);
            EOS_VM_ASSERT(err == 0, wasm_bad_alloc, "mprotect failed");
         }
         page = -1;
      }

      template <typename T>
      inline T* get_base_ptr() const {
         return reinterpret_cast<T*>(raw);
      }
      template <typename T>
      inline T* create_pointer(uint32_t offset) { return reinterpret_cast<T*>(raw + offset); }
      inline int32_t get_current_page() const { return page; }
      bool is_in_region(char* p) { return p >= raw && p < raw + max_memory; }

      span<std::byte> get_span() const {
         const std::size_t syspagesize = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
         return {(std::byte*)raw - syspagesize, max_memory + 2*syspagesize};
      }
   };
}} // namespace eosio::vm
