// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Callgrind client requests for benchmarks/perf_gate/cases.py, which loads
// this library with ctypes. Outside Valgrind each request is a no-op.

// Switching instrumentation on or off zeroes Callgrind's running total but
// not the total at the last dump, from which a dump's "summary:" is taken:
// zero the counters after switching on, and dump before switching off.

#include <valgrind/callgrind.h>

void perf_gate_start(void) {
  CALLGRIND_START_INSTRUMENTATION;
  CALLGRIND_ZERO_STATS;
}

void perf_gate_stop(const char *name) {
  CALLGRIND_DUMP_STATS_AT(name);
  CALLGRIND_STOP_INSTRUMENTATION;
}

// CPython's small-object allocator (pymalloc) keeps, for each of its 32
// size classes, the pools that are partly used, and their free blocks in
// the order they were freed. A case's allocations take those blocks first,
// so what its allocations and frees cost depends on what earlier code left:
// whether a block is popped from a free list or carved from the pool,
// whether a free makes a full pool usable again or an empty one free.
// perf_gate_settle_pymalloc gives every size class the same state before
// each case: it takes every free block of the partly used pools (so those
// pools are full), then one new pool, in which it keeps one block in use
// and frees the others from the last to the first (so its free list holds
// every other block, in address order, whether the pool is new or was used
// before). The case then starts in that pool, in every size class.
// perf_gate_release_pymalloc frees what it took, after the case.
//
// It reads the pool's header, which is CPython's (Include/internal/
// pycore_obmalloc.h, 3.12 and 3.13 on 64-bit: 16 KiB pools with the radix
// tree); a header that does not name the size class asked for stops it
// with an error. Call both through ctypes.PyDLL: the allocator needs the
// GIL.

#include <stddef.h>
#include <stdint.h>

void *PyObject_Malloc(size_t size);
void PyObject_Free(void *block);

#define PG_POOL_SIZE ((uintptr_t)1 << 14)
#define PG_ALIGNMENT 16
#define PG_CLASSES (512 / PG_ALIGNMENT)
#define PG_HELD (1 << 21)

struct pg_pool {
  union {
    void *padding;
    unsigned int count;
  } ref;
  void *freeblock;
  void *nextpool;
  void *prevpool;
  unsigned int arenaindex;
  unsigned int szidx;
  unsigned int nextoffset;
  unsigned int maxnextoffset;
};

// Not from either allocator, so that taking them moves neither.
static void *held[PG_HELD];
static size_t n_held;
static void *pool_blocks[PG_POOL_SIZE / PG_ALIGNMENT];

static struct pg_pool *pool_of(void *block) {
  return (struct pg_pool *)((uintptr_t)block & ~(PG_POOL_SIZE - 1));
}

// 0, or -1 when a header is not the allocator's, -2 when out of memory, -3
// when too many blocks are free. (A count would be a new int object, in the
// settled allocator, when above 256.)
int perf_gate_settle_pymalloc(void) {
  for (unsigned int c = 0; c < PG_CLASSES; c++) {
    size_t size = (size_t)(c + 1) * PG_ALIGNMENT;
    void *first;
    for (;;) {
      void *block = PyObject_Malloc(size);
      if (block == NULL)
        return -2;
      struct pg_pool *pool = pool_of(block);
      if (pool->szidx != c)
        return -1;
      if (pool->ref.count == 1) { // the class's first block of a new pool
        first = block;
        break;
      }
      if (n_held == PG_HELD)
        return -3;
      held[n_held++] = block;
    }
    struct pg_pool *pool = pool_of(first);
    pool_blocks[((uintptr_t)first - (uintptr_t)pool) / size] = first;
    while (pool->freeblock != NULL || pool->nextoffset <= pool->maxnextoffset) {
      void *block = PyObject_Malloc(size);
      if (block == NULL)
        return -2;
      if (pool_of(block) != pool)
        return -1;
      pool_blocks[((uintptr_t)block - (uintptr_t)pool) / size] = block;
    }
    // Every block of the pool is in use. Keep the lowest (the first block a
    // new pool gives; a pool used before may give another) and free the
    // others, highest address first, so that the free list is in address
    // order.
    void *lowest = NULL;
    for (size_t k = 0; k < PG_POOL_SIZE / PG_ALIGNMENT && lowest == NULL; k++)
      lowest = pool_blocks[k];
    for (size_t k = PG_POOL_SIZE / PG_ALIGNMENT; k-- > 0;) {
      void *block = pool_blocks[k];
      pool_blocks[k] = NULL;
      if (block != NULL && block != lowest)
        PyObject_Free(block);
    }
    if (n_held == PG_HELD)
      return -3;
    held[n_held++] = lowest;
  }
  return 0;
}

void perf_gate_release_pymalloc(void) {
  while (n_held > 0)
    PyObject_Free(held[--n_held]);
}

// pymalloc tells its arenas' blocks from other memory, on every free and
// realloc, by a radix tree of 1 MiB address ranges. An arena (1 MiB) that
// does not start on a 1 MiB boundary spans two ranges, and the test of a
// block in its second range stops after one comparison where one in its
// first range takes three. So _PyObject_Free and _PyObject_Realloc cost
// about 4 instructions more per call when a case's blocks lie in the first
// part of their arena, which depends on where the arena was mapped: after a
// module change that did no work in first_idle_replacement, 9 of its 11
// starting states paid it where 3 had. With perf_gate_align_arenas, called
// before the package is imported, every arena mapped afterwards starts on a
// 1 MiB boundary, so every block's test takes the same path.

#include <sys/mman.h>

#define PG_ARENA_SIZE ((size_t)1 << 20)

typedef struct {
  void *ctx;
  void *(*alloc)(void *ctx, size_t size);
  void (*free)(void *ctx, void *ptr, size_t size);
} pg_arena_allocator;

void PyObject_SetArenaAllocator(pg_arena_allocator *allocator);

static void *pg_arena_alloc(void *ctx, size_t size) {
  (void)ctx;
  if (size != PG_ARENA_SIZE) {
    void *map = mmap(NULL, size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return map == MAP_FAILED ? NULL : map;
  }
  // Map twice the size, then unmap what lies before the first boundary
  // and after the arena.
  char *map = mmap(NULL, 2 * PG_ARENA_SIZE, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (map == MAP_FAILED)
    return NULL;
  uintptr_t start = ((uintptr_t)map + PG_ARENA_SIZE - 1) & ~(PG_ARENA_SIZE - 1);
  size_t head = start - (uintptr_t)map;
  if (head)
    munmap(map, head);
  if (PG_ARENA_SIZE - head)
    munmap((char *)start + PG_ARENA_SIZE, PG_ARENA_SIZE - head);
  return (void *)start;
}

// Frees the arenas mapped before too: they were mapped with this size.
static void pg_arena_free(void *ctx, void *ptr, size_t size) {
  (void)ctx;
  munmap(ptr, size);
}

static pg_arena_allocator pg_arenas = {NULL, pg_arena_alloc, pg_arena_free};

void perf_gate_align_arenas(void) { PyObject_SetArenaAllocator(&pg_arenas); }
