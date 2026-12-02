/* Native C11 bulk BPE tokenizer and exact-parity BFD sequence packer for Halo data preparation. */
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Unicode class nibbles matching halo/data/pipeline/unicode_tables.py. */
#define C_OTHER 0u
#define C_SPACE 1u
#define C_NUM 2u
#define C_MARK 3u
#define C_LU 4u
#define C_LL 5u
#define C_LT 6u
#define C_LM 7u
#define C_LO 8u
#define FLAG_NFC_UNSAFE 0x80u

#define REGEX_NONE 0
#define REGEX_CL100K 1
#define REGEX_O200K 2
#define REGEX_TEKKEN 3
#define REGEX_GPT2 4

#define CANONICAL_BIT 0x80000000u
#define LEN_MASK 0x7FFFFFFFu

static const uint8_t ASCII_CLASS[128] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0,
    0, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0,
    0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 0, 0, 0, 0, 0,
};

static inline bool is_letter(uint8_t c) { return c >= C_LU; }
static inline bool is_upper_like(uint8_t c) {
    return c == C_LU || c == C_LT || c == C_LM || c == C_LO || c == C_MARK;
}
static inline bool is_lower_like(uint8_t c) {
    return c == C_LL || c == C_LM || c == C_LO || c == C_MARK;
}
static inline bool is_rn(uint32_t cp) { return cp == '\r' || cp == '\n'; }
static inline bool is_not_rn_l_n(uint32_t cp, uint8_t c) { return !is_rn(cp) && !is_letter(c) && c != C_NUM; }
static inline bool is_not_s_l_n(uint8_t c) { return c != C_SPACE && !is_letter(c) && c != C_NUM; }

static inline uint64_t hash_u64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

static inline uint64_t load_le_small(const uint8_t *p, size_t n) {
    uint64_t v = 0;
    switch (n) {
        case 8: v |= (uint64_t)p[7] << 56; /* fall through */
        case 7: v |= (uint64_t)p[6] << 48; /* fall through */
        case 6: v |= (uint64_t)p[5] << 40; /* fall through */
        case 5: v |= (uint64_t)p[4] << 32; /* fall through */
        case 4: v |= (uint64_t)p[3] << 24; /* fall through */
        case 3: v |= (uint64_t)p[2] << 16; /* fall through */
        case 2: v |= (uint64_t)p[1] << 8;  /* fall through */
        case 1: v |= (uint64_t)p[0];       break;
        default: break;
    }
    return v;
}

static inline bool bytes_eq(const uint8_t *a, const uint8_t *b, size_t n) {
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t wa, wb;
        memcpy(&wa, a + i, 8);
        memcpy(&wb, b + i, 8);
        if (wa != wb) return false;
        i += 8;
    }
    while (i < n) {
        if (a[i] != b[i]) return false;
        ++i;
    }
    return true;
}

static inline uint64_t hash_bytes(const uint8_t *p, size_t n) {
    if (n <= 8) {
        uint64_t h = hash_u64(load_le_small(p, n) ^ ((uint64_t)n * 0x9e3779b97f4a7c15ULL));
        return h ? h : 1ULL;
    }
    uint64_t h = 14695981039346656037ULL ^ ((uint64_t)n * 0x9e3779b97f4a7c15ULL);
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h ^= w;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 27;
        i += 8;
    }
    if (i < n) {
        h ^= load_le_small(p + i, n - i);
        h *= 0x94d049bb133111ebULL;
    }
    h ^= h >> 31;
    return h ? h : 1ULL;
}

static inline size_t decode_utf8(const uint8_t *s, size_t len, uint32_t *cp) {
    uint8_t b0 = s[0];
    if (b0 < 0x80) {
        *cp = b0;
        return 1;
    }
    if ((b0 & 0xE0) == 0xC0 && len >= 2) {
        *cp = (((uint32_t)(b0 & 0x1F)) << 6) | (s[1] & 0x3F);
        return 2;
    }
    if ((b0 & 0xF0) == 0xE0 && len >= 3) {
        *cp = (((uint32_t)(b0 & 0x0F)) << 12) | (((uint32_t)(s[1] & 0x3F)) << 6) | (s[2] & 0x3F);
        return 3;
    }
    if ((b0 & 0xF8) == 0xF0 && len >= 4) {
        uint32_t v = (((uint32_t)(b0 & 0x07)) << 18) | (((uint32_t)(s[1] & 0x3F)) << 12) |
                     (((uint32_t)(s[2] & 0x3F)) << 6) | (s[3] & 0x3F);
        *cp = v < 0x110000 ? v : 0xFFFD;
        return 4;
    }
    *cp = 0xFFFD;
    return 1;
}

/* Simple growable buffers. */
typedef struct { uint8_t *data; size_t len, cap; } U8Buf;
typedef struct { int32_t *data; size_t len, cap; } I32Buf;
typedef struct { int64_t *data; size_t len, cap; } I64Buf;

static inline void u8_reserve(U8Buf *b, size_t need) {
    if (need <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2 : 64;
    while (nc < need) nc *= 2;
    b->data = (uint8_t *)realloc(b->data, nc);
    b->cap = nc;
}
static inline void u8_push(U8Buf *b, uint8_t v) {
    if (b->len >= b->cap) u8_reserve(b, b->len + 1);
    b->data[b->len++] = v;
}
static inline void u8_append(U8Buf *b, const uint8_t *src, size_t n) {
    if (n == 0) return;
    if (b->len + n > b->cap) u8_reserve(b, b->len + n);
    memcpy(b->data + b->len, src, n);
    b->len += n;
}
static inline void u8_free(U8Buf *b) { free(b->data); b->data = NULL; b->len = b->cap = 0; }

static inline void i32_reserve(I32Buf *b, size_t need) {
    if (need <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2 : 64;
    while (nc < need) nc *= 2;
    b->data = (int32_t *)realloc(b->data, nc * sizeof(int32_t));
    b->cap = nc;
}
static inline void i32_push(I32Buf *b, int32_t v) {
    if (b->len >= b->cap) i32_reserve(b, b->len + 1);
    b->data[b->len++] = v;
}
static inline void i32_append(I32Buf *b, const int32_t *src, size_t n) {
    if (n == 0) return;
    if (b->len + n > b->cap) i32_reserve(b, b->len + n);
    memcpy(b->data + b->len, src, n * sizeof(int32_t));
    b->len += n;
}
static inline void i32_free(I32Buf *b) { free(b->data); b->data = NULL; b->len = b->cap = 0; }

static inline void i64_reserve(I64Buf *b, size_t need) {
    if (need <= b->cap) return;
    size_t nc = b->cap ? b->cap * 2 : 32;
    while (nc < need) nc *= 2;
    b->data = (int64_t *)realloc(b->data, nc * sizeof(int64_t));
    b->cap = nc;
}
static inline void i64_push(I64Buf *b, int64_t v) {
    if (b->len >= b->cap) i64_reserve(b, b->len + 1);
    b->data[b->len++] = v;
}
static inline void i64_free(I64Buf *b) { free(b->data); b->data = NULL; b->len = b->cap = 0; }

/* Minimal pthread parallel-for helper. */
typedef void (*WorkerFn)(int32_t tid, void *ctx);
typedef struct { WorkerFn fn; void *ctx; int32_t tid; } ThreadArg;

static void *pthread_trampoline(void *p) {
    ThreadArg *a = (ThreadArg *)p;
    a->fn(a->tid, a->ctx);
    return NULL;
}

static void run_parallel(int32_t nthreads, WorkerFn fn, void *ctx) {
    if (nthreads <= 1) {
        fn(0, ctx);
        return;
    }
    pthread_t *ths = (pthread_t *)malloc((size_t)(nthreads - 1) * sizeof(pthread_t));
    ThreadArg *args = (ThreadArg *)malloc((size_t)(nthreads - 1) * sizeof(ThreadArg));
    for (int32_t t = 1; t < nthreads; ++t) {
        args[t - 1].fn = fn;
        args[t - 1].ctx = ctx;
        args[t - 1].tid = t;
        pthread_create(&ths[t - 1], NULL, pthread_trampoline, &args[t - 1]);
    }
    fn(0, ctx);
    for (int32_t t = 1; t < nthreads; ++t) pthread_join(ths[t - 1], NULL);
    free(ths);
    free(args);
}

/* GPT-2 ByteLevel inverse table: Unicode code point (0..511) -> raw byte (0..255), or -1. */
static int16_t g_bl_inv[512];
static pthread_once_t g_bl_once = PTHREAD_ONCE_INIT;

static void init_byte_level_inv(void) {
    for (int i = 0; i < 512; ++i) g_bl_inv[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            g_bl_inv[b] = (int16_t)b;
        } else {
            g_bl_inv[256 + n] = (int16_t)b;
            ++n;
        }
    }
}

static bool decode_byte_level(const uint8_t *utf8, size_t len, U8Buf *out) {
    out->len = 0;
    u8_reserve(out, len);
    size_t i = 0;
    while (i < len) {
        uint32_t cp = 0;
        i += decode_utf8(utf8 + i, len - i, &cp);
        if (cp >= 512 || g_bl_inv[cp] < 0) return false;
        out->data[out->len++] = (uint8_t)g_bl_inv[cp];
    }
    return true;
}

/* Flat read-only hash map: byte slice -> token ID (16 bytes/slot, <=33% load). */
typedef struct {
    uint32_t hash32;
    uint32_t offset;
    uint32_t len_flags;
    int32_t id;
} VocabSlot;

typedef struct {
    U8Buf arena;
    VocabSlot *slots;
    size_t cap;
    size_t mask;
    size_t count;
} VocabMap;

static inline uint32_t tag32(uint64_t h) {
    uint32_t t = (uint32_t)(h ^ (h >> 32));
    return t ? t : 1u;
}

static void vocab_init(VocabMap *v, size_t initial_cap, size_t arena_reserve) {
    size_t cap = 1024;
    while (cap < initial_cap) cap <<= 1;
    v->slots = (VocabSlot *)calloc(cap, sizeof(VocabSlot));
    v->cap = cap;
    v->mask = cap - 1;
    v->count = 0;
    memset(&v->arena, 0, sizeof(v->arena));
    u8_reserve(&v->arena, arena_reserve);
}

static void vocab_free(VocabMap *v) {
    free(v->slots);
    u8_free(&v->arena);
    memset(v, 0, sizeof(*v));
}

static void vocab_rehash(VocabMap *v) {
    size_t ncap = v->cap * 2;
    size_t nmask = ncap - 1;
    VocabSlot *ns = (VocabSlot *)calloc(ncap, sizeof(VocabSlot));
    for (size_t i = 0; i < v->cap; ++i) {
        if (v->slots[i].hash32 == 0) continue;
        uint64_t h = hash_bytes(v->arena.data + v->slots[i].offset, v->slots[i].len_flags & LEN_MASK);
        size_t pos = h & nmask;
        while (ns[pos].hash32 != 0) pos = (pos + 1) & nmask;
        ns[pos] = v->slots[i];
    }
    free(v->slots);
    v->slots = ns;
    v->cap = ncap;
    v->mask = nmask;
}

static void vocab_insert(VocabMap *v, const uint8_t *data, uint32_t len, int32_t id) {
    if ((v->count + 1) * 3 >= v->cap) vocab_rehash(v);
    uint64_t h = hash_bytes(data, len);
    uint32_t t = tag32(h);
    size_t pos = h & v->mask;
    while (v->slots[pos].hash32 != 0) {
        if (v->slots[pos].hash32 == t && (v->slots[pos].len_flags & LEN_MASK) == len &&
            bytes_eq(v->arena.data + v->slots[pos].offset, data, len)) {
            v->slots[pos].id = id;
            return;
        }
        pos = (pos + 1) & v->mask;
    }
    uint32_t off = (uint32_t)v->arena.len;
    u8_append(&v->arena, data, len);
    v->slots[pos].hash32 = t;
    v->slots[pos].offset = off;
    v->slots[pos].len_flags = len;
    v->slots[pos].id = id;
    ++v->count;
}

static inline int32_t vocab_find(const VocabMap *v, const uint8_t *data, uint32_t len, uint64_t h) {
    uint32_t t = tag32(h);
    size_t pos = h & v->mask;
    while (v->slots[pos].hash32 != 0) {
        if (v->slots[pos].hash32 == t && (v->slots[pos].len_flags & LEN_MASK) == len &&
            bytes_eq(v->arena.data + v->slots[pos].offset, data, len)) {
            return v->slots[pos].id;
        }
        pos = (pos + 1) & v->mask;
    }
    return -1;
}

static inline int32_t vocab_find_direct(const VocabMap *v, const uint8_t *data, uint32_t len, uint64_t h) {
    uint32_t t = tag32(h);
    size_t pos = h & v->mask;
    uint32_t want = len | CANONICAL_BIT;
    while (v->slots[pos].hash32 != 0) {
        if (v->slots[pos].hash32 == t && v->slots[pos].len_flags == want &&
            bytes_eq(v->arena.data + v->slots[pos].offset, data, len)) {
            return v->slots[pos].id;
        }
        pos = (pos + 1) & v->mask;
    }
    return -1;
}

/* Flat read-only hash map: (id_a << 32 | id_b) -> (rank, merged_id). */
typedef struct {
    uint64_t key;
    uint32_t rank;
    int32_t merged_id;
} MergeSlot;

typedef struct {
    MergeSlot *slots;
    size_t cap;
    size_t mask;
    size_t count;
} MergeMap;

static void merges_init(MergeMap *m, size_t initial_cap) {
    size_t cap = 1024;
    while (cap < initial_cap) cap <<= 1;
    m->slots = (MergeSlot *)malloc(cap * sizeof(MergeSlot));
    for (size_t i = 0; i < cap; ++i) {
        m->slots[i].key = UINT64_MAX;
        m->slots[i].rank = UINT32_MAX;
        m->slots[i].merged_id = -1;
    }
    m->cap = cap;
    m->mask = cap - 1;
    m->count = 0;
}

static void merges_free(MergeMap *m) {
    free(m->slots);
    memset(m, 0, sizeof(*m));
}

static void merges_rehash(MergeMap *m) {
    size_t ncap = m->cap * 2;
    size_t nmask = ncap - 1;
    MergeSlot *ns = (MergeSlot *)malloc(ncap * sizeof(MergeSlot));
    for (size_t i = 0; i < ncap; ++i) {
        ns[i].key = UINT64_MAX;
        ns[i].rank = UINT32_MAX;
        ns[i].merged_id = -1;
    }
    for (size_t i = 0; i < m->cap; ++i) {
        if (m->slots[i].key == UINT64_MAX) continue;
        size_t pos = hash_u64(m->slots[i].key) & nmask;
        while (ns[pos].key != UINT64_MAX) pos = (pos + 1) & nmask;
        ns[pos] = m->slots[i];
    }
    free(m->slots);
    m->slots = ns;
    m->cap = ncap;
    m->mask = nmask;
}

static void merges_insert(MergeMap *m, int32_t a, int32_t b, uint32_t rank, int32_t merged_id) {
    if ((m->count + 1) * 2 >= m->cap) merges_rehash(m);
    uint64_t key = (((uint64_t)(uint32_t)a) << 32) | (uint32_t)b;
    size_t pos = hash_u64(key) & m->mask;
    while (m->slots[pos].key != UINT64_MAX) {
        if (m->slots[pos].key == key) {
            if (rank < m->slots[pos].rank) {
                m->slots[pos].rank = rank;
                m->slots[pos].merged_id = merged_id;
            }
            return;
        }
        pos = (pos + 1) & m->mask;
    }
    m->slots[pos].key = key;
    m->slots[pos].rank = rank;
    m->slots[pos].merged_id = merged_id;
    ++m->count;
}

static inline bool merges_find(const MergeMap *m, int32_t a, int32_t b, uint32_t *rank, int32_t *merged_id) {
    uint64_t key = (((uint64_t)(uint32_t)a) << 32) | (uint32_t)b;
    size_t pos = hash_u64(key) & m->mask;
    while (m->slots[pos].key != UINT64_MAX) {
        if (m->slots[pos].key == key) {
            *rank = m->slots[pos].rank;
            *merged_id = m->slots[pos].merged_id;
            return true;
        }
        pos = (pos + 1) & m->mask;
    }
    return false;
}

/* Thread-local L2-resident word cache for out-of-vocab / multi-token pieces. */
#define WC_SLOTS 4096u
#define WC_MASK (WC_SLOTS - 1u)
#define WC_MAX_KEY 64u
#define WC_MAX_ARENA (1024u * 1024u)

typedef struct {
    uint64_t hash;
    uint64_t key_data;
    int32_t val_data;
    uint16_t key_len;
    uint16_t val_len;
} WordCacheEntry;

typedef struct {
    WordCacheEntry *slots;
    U8Buf key_arena;
    I32Buf val_arena;
} WordCache;

static void wc_init(WordCache *c) {
    c->slots = (WordCacheEntry *)calloc(WC_SLOTS, sizeof(WordCacheEntry));
    memset(&c->key_arena, 0, sizeof(c->key_arena));
    memset(&c->val_arena, 0, sizeof(c->val_arena));
    u8_reserve(&c->key_arena, 64 * 1024);
    i32_reserve(&c->val_arena, 16 * 1024);
}

static void wc_free(WordCache *c) {
    free(c->slots);
    u8_free(&c->key_arena);
    i32_free(&c->val_arena);
}

static inline bool wc_lookup(const WordCache *c, const uint8_t *ptr, uint32_t len, uint64_t h, I32Buf *out) {
    const WordCacheEntry *e = &c->slots[h & WC_MASK];
    if (e->hash != h || e->key_len != len) return false;
    if (len <= 8) {
        if (e->key_data != load_le_small(ptr, len)) return false;
    } else {
        if (!bytes_eq(c->key_arena.data + e->key_data, ptr, len)) return false;
    }
    if (e->val_len == 1) {
        i32_push(out, e->val_data);
    } else {
        i32_append(out, c->val_arena.data + e->val_data, e->val_len);
    }
    return true;
}

static inline void wc_store(WordCache *c, const uint8_t *ptr, uint32_t len, uint64_t h, const int32_t *ids, size_t n) {
    if (len > WC_MAX_KEY || n == 0 || n > 65535) return;
    if (c->key_arena.len + len > WC_MAX_ARENA || c->val_arena.len + n > WC_MAX_ARENA / sizeof(int32_t)) {
        memset(c->slots, 0, WC_SLOTS * sizeof(WordCacheEntry));
        c->key_arena.len = 0;
        c->val_arena.len = 0;
    }
    WordCacheEntry *e = &c->slots[h & WC_MASK];
    e->hash = h;
    e->key_len = (uint16_t)len;
    e->val_len = (uint16_t)n;
    if (len <= 8) {
        e->key_data = load_le_small(ptr, len);
    } else {
        e->key_data = c->key_arena.len;
        u8_append(&c->key_arena, ptr, len);
    }
    if (n == 1) {
        e->val_data = ids[0];
    } else {
        e->val_data = (int32_t)c->val_arena.len;
        i32_append(&c->val_arena, ids, n);
    }
}

/* Reusable scratch for O(L log L) heap BPE. */
typedef struct {
    uint64_t rank_pos;
    int32_t merged;
    int32_t a;
    int32_t b;
} HeapItem;

typedef struct {
    I32Buf syms;
    I32Buf prev;
    I32Buf next;
    U8Buf alive;
    HeapItem *heap;
    size_t heap_len;
    size_t heap_cap;
    I32Buf touched;
} HeapScratch;

static void hs_init(HeapScratch *hs) {
    memset(hs, 0, sizeof(*hs));
    i32_reserve(&hs->syms, 512);
}

static void hs_free(HeapScratch *hs) {
    i32_free(&hs->syms);
    i32_free(&hs->prev);
    i32_free(&hs->next);
    u8_free(&hs->alive);
    free(hs->heap);
    i32_free(&hs->touched);
}

static inline void hs_push(HeapScratch *hs, HeapItem it) {
    if (hs->heap_len >= hs->heap_cap) {
        size_t nc = hs->heap_cap ? hs->heap_cap * 2 : 256;
        hs->heap = (HeapItem *)realloc(hs->heap, nc * sizeof(HeapItem));
        hs->heap_cap = nc;
    }
    size_t i = hs->heap_len++;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (hs->heap[p].rank_pos <= it.rank_pos) break;
        hs->heap[i] = hs->heap[p];
        i = p;
    }
    hs->heap[i] = it;
}

static inline HeapItem hs_pop(HeapScratch *hs) {
    HeapItem top = hs->heap[0];
    HeapItem last = hs->heap[--hs->heap_len];
    size_t n = hs->heap_len;
    if (n > 0) {
        size_t i = 0;
        while (true) {
            size_t l = (i << 1) + 1;
            if (l >= n) break;
            size_t r = l + 1;
            size_t sm = (r < n && hs->heap[r].rank_pos < hs->heap[l].rank_pos) ? r : l;
            if (last.rank_pos <= hs->heap[sm].rank_pos) break;
            hs->heap[i] = hs->heap[sm];
            i = sm;
        }
        hs->heap[i] = last;
    }
    return top;
}

typedef struct {
    uint32_t offset;
    uint32_t len;
} AddedLit;

typedef struct {
    VocabMap vocab;
    MergeMap merges;
    int32_t byte_to_id[256];
    int32_t sp_ascii_to_id[128];
    uint8_t sp_break_before_space[128];
    uint8_t *uclass;  /* 0x110000 bytes */
    U8Buf added_arena;
    AddedLit *added_lits;
    size_t added_count;
    size_t added_cap;
    uint8_t added_1byte[256];
    uint8_t added_first[256];
    uint8_t added_2byte[8192];
    uint8_t scan_flag[256];
    int single_added_byte;
    bool has_added_1byte;
    int regex_kind;
    bool is_byte_level;
    bool ignore_merges;
    bool byte_fallback;
    bool needs_nfc;
    int32_t unk_id;
    bool fuse_unk;
} BpeModel;

static inline uint8_t cp_raw(const BpeModel *m, uint32_t cp) {
    return cp < 0x110000 ? m->uclass[cp] : 0;
}
static inline uint8_t cp_class(const BpeModel *m, uint32_t cp) {
    return cp_raw(m, cp) & 0x0Fu;
}

/* Minimal RFC-8259 JSON cursor. */
typedef struct {
    const char *s;
    size_t len;
    size_t pos;
} JsonCursor;

static inline void jc_skip_ws(JsonCursor *c) {
    while (c->pos < c->len) {
        char ch = c->s[c->pos];
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') ++c->pos;
        else break;
    }
}

static inline int hex_val(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

static inline void append_utf8(U8Buf *out, uint32_t cp) {
    if (cp < 0x80) {
        u8_push(out, (uint8_t)cp);
    } else if (cp < 0x800) {
        u8_push(out, (uint8_t)(0xC0 | (cp >> 6)));
        u8_push(out, (uint8_t)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        u8_push(out, (uint8_t)(0xE0 | (cp >> 12)));
        u8_push(out, (uint8_t)(0x80 | ((cp >> 6) & 0x3F)));
        u8_push(out, (uint8_t)(0x80 | (cp & 0x3F)));
    } else {
        u8_push(out, (uint8_t)(0xF0 | (cp >> 18)));
        u8_push(out, (uint8_t)(0x80 | ((cp >> 12) & 0x3F)));
        u8_push(out, (uint8_t)(0x80 | ((cp >> 6) & 0x3F)));
        u8_push(out, (uint8_t)(0x80 | (cp & 0x3F)));
    }
}

static bool jc_parse_string(JsonCursor *c, U8Buf *out) {
    jc_skip_ws(c);
    if (c->pos >= c->len || c->s[c->pos] != '"') return false;
    ++c->pos;
    out->len = 0;
    while (c->pos < c->len) {
        char ch = c->s[c->pos++];
        if (ch == '"') return true;
        if (ch != '\\') {
            u8_push(out, (uint8_t)ch);
            continue;
        }
        if (c->pos >= c->len) return false;
        char e = c->s[c->pos++];
        switch (e) {
            case '"': u8_push(out, '"'); break;
            case '\\': u8_push(out, '\\'); break;
            case '/': u8_push(out, '/'); break;
            case 'b': u8_push(out, '\b'); break;
            case 'f': u8_push(out, '\f'); break;
            case 'n': u8_push(out, '\n'); break;
            case 'r': u8_push(out, '\r'); break;
            case 't': u8_push(out, '\t'); break;
            case 'u': {
                if (c->pos + 4 > c->len) return false;
                int h0 = hex_val(c->s[c->pos]), h1 = hex_val(c->s[c->pos + 1]),
                    h2 = hex_val(c->s[c->pos + 2]), h3 = hex_val(c->s[c->pos + 3]);
                if ((h0 | h1 | h2 | h3) < 0) return false;
                uint32_t u = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                c->pos += 4;
                if (u >= 0xD800 && u <= 0xDBFF && c->pos + 6 <= c->len &&
                    c->s[c->pos] == '\\' && c->s[c->pos + 1] == 'u') {
                    int l0 = hex_val(c->s[c->pos + 2]), l1 = hex_val(c->s[c->pos + 3]),
                        l2 = hex_val(c->s[c->pos + 4]), l3 = hex_val(c->s[c->pos + 5]);
                    if ((l0 | l1 | l2 | l3) >= 0) {
                        uint32_t low = (uint32_t)((l0 << 12) | (l1 << 8) | (l2 << 4) | l3);
                        if (low >= 0xDC00 && low <= 0xDFFF) {
                            u = 0x10000u + (((u - 0xD800u) << 10) | (low - 0xDC00u));
                            c->pos += 6;
                        }
                    }
                }
                append_utf8(out, u);
                break;
            }
            default: return false;
        }
    }
    return false;
}

static bool jc_parse_int(JsonCursor *c, int64_t *val) {
    jc_skip_ws(c);
    if (c->pos >= c->len) return false;
    bool neg = false;
    if (c->s[c->pos] == '-') { neg = true; ++c->pos; }
    if (c->pos >= c->len || c->s[c->pos] < '0' || c->s[c->pos] > '9') return false;
    int64_t v = 0;
    while (c->pos < c->len && c->s[c->pos] >= '0' && c->s[c->pos] <= '9') {
        v = v * 10 + (c->s[c->pos++] - '0');
    }
    *val = neg ? -v : v;
    return true;
}

static bool jc_parse_bool(JsonCursor *c, bool *val) {
    jc_skip_ws(c);
    if (c->pos + 4 <= c->len && memcmp(c->s + c->pos, "true", 4) == 0) {
        c->pos += 4;
        *val = true;
        return true;
    }
    if (c->pos + 5 <= c->len && memcmp(c->s + c->pos, "false", 5) == 0) {
        c->pos += 5;
        *val = false;
        return true;
    }
    return false;
}

static bool jc_is_null(JsonCursor *c) {
    jc_skip_ws(c);
    if (c->pos + 4 <= c->len && memcmp(c->s + c->pos, "null", 4) == 0) {
        c->pos += 4;
        return true;
    }
    return false;
}

static bool jc_skip_value(JsonCursor *c) {
    jc_skip_ws(c);
    if (c->pos >= c->len) return false;
    char ch = c->s[c->pos];
    if (ch == '"') {
        ++c->pos;
        while (c->pos < c->len) {
            char sc = c->s[c->pos++];
            if (sc == '\\') {
                if (c->pos >= c->len) return false;
                ++c->pos;
            } else if (sc == '"') {
                return true;
            }
        }
        return false;
    }
    if (ch == '{' || ch == '[') {
        int depth = 1;
        ++c->pos;
        while (c->pos < c->len && depth > 0) {
            char sc = c->s[c->pos++];
            if (sc == '"') {
                while (c->pos < c->len) {
                    char q = c->s[c->pos++];
                    if (q == '\\') {
                        if (c->pos >= c->len) return false;
                        ++c->pos;
                    } else if (q == '"') {
                        break;
                    }
                }
            } else if (sc == '{' || sc == '[') {
                ++depth;
            } else if (sc == '}' || sc == ']') {
                --depth;
            }
        }
        return depth == 0;
    }
    while (c->pos < c->len) {
        char sc = c->s[c->pos];
        if (sc == ',' || sc == '}' || sc == ']' || sc == ' ' || sc == '\t' || sc == '\n' || sc == '\r') break;
        ++c->pos;
    }
    return true;
}

static inline bool buf_eq_lit(const U8Buf *b, const char *lit) {
    size_t n = strlen(lit);
    return b->len == n && (n == 0 || memcmp(b->data, lit, n) == 0);
}

/* Contraction matchers. */
static inline size_t match_contraction_ci(const uint8_t *s, size_t len) {
    if (len < 2 || s[0] != '\'') return 0;
    uint8_t c1 = s[1] | 0x20u;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (len >= 3) {
        uint8_t c2 = s[2] | 0x20u;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

static inline size_t match_contraction_cs(const uint8_t *s, size_t len) {
    if (len < 2 || s[0] != '\'') return 0;
    uint8_t c1 = s[1];
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (len >= 3) {
        uint8_t c2 = s[2];
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

/* Exact greedy BPE on short symbol array (len <= 64). */
static inline void bpe_short(const BpeModel *m, int32_t *syms, size_t *n_ptr) {
    size_t n = *n_ptr;
    while (n >= 2) {
        uint32_t best_rank = UINT32_MAX;
        int32_t best_a = -1, best_b = -1, best_merged = -1;
        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t rank;
            int32_t merged;
            if (merges_find(&m->merges, syms[i], syms[i + 1], &rank, &merged) && rank < best_rank) {
                best_rank = rank;
                best_a = syms[i];
                best_b = syms[i + 1];
                best_merged = merged;
            }
        }
        if (best_rank == UINT32_MAX) break;
        size_t w = 0;
        for (size_t i = 0; i < n;) {
            if (i + 1 < n && syms[i] == best_a && syms[i + 1] == best_b) {
                syms[w++] = best_merged;
                i += 2;
            } else {
                syms[w++] = syms[i++];
            }
        }
        n = w;
    }
    *n_ptr = n;
}

static void bpe_heap(const BpeModel *m, HeapScratch *hs) {
    const size_t n = hs->syms.len;
    if (n < 2) return;
    i32_reserve(&hs->prev, n);
    i32_reserve(&hs->next, n);
    u8_reserve(&hs->alive, n);
    int32_t *syms = hs->syms.data;
    int32_t *prev = hs->prev.data;
    int32_t *next = hs->next.data;
    uint8_t *alive = hs->alive.data;
    memset(alive, 1, n);
    hs->heap_len = 0;
    for (size_t i = 0; i < n; ++i) {
        prev[i] = (int32_t)i - 1;
        next[i] = (i + 1 < n) ? (int32_t)(i + 1) : -1;
    }
    for (size_t i = 0; i + 1 < n; ++i) {
        int32_t j = next[i];
        uint32_t rank;
        int32_t merged;
        if (merges_find(&m->merges, syms[i], syms[j], &rank, &merged)) {
            HeapItem it = {(((uint64_t)rank) << 32) | (uint32_t)i, merged, syms[i], syms[j]};
            hs_push(hs, it);
        }
    }
    while (hs->heap_len > 0) {
        uint32_t cur_rank = (uint32_t)(hs->heap[0].rank_pos >> 32);
        hs->touched.len = 0;
        while (hs->heap_len > 0 && (uint32_t)(hs->heap[0].rank_pos >> 32) == cur_rank) {
            HeapItem it = hs_pop(hs);
            int32_t i = (int32_t)(it.rank_pos & 0xFFFFFFFFu);
            if (!alive[i]) continue;
            int32_t j = next[i];
            if (j < 0 || !alive[j] || syms[i] != it.a || syms[j] != it.b) continue;
            syms[i] = it.merged;
            alive[j] = 0;
            int32_t k = next[j];
            next[i] = k;
            if (k >= 0) prev[k] = i;
            i32_push(&hs->touched, i);
        }
        for (size_t t = 0; t < hs->touched.len; ++t) {
            int32_t i = hs->touched.data[t];
            if (!alive[i]) continue;
            if (prev[i] >= 0) {
                int32_t p = prev[i];
                int32_t q = next[p];
                uint32_t rank;
                int32_t merged;
                if (q >= 0 && merges_find(&m->merges, syms[p], syms[q], &rank, &merged)) {
                    HeapItem it = {(((uint64_t)rank) << 32) | (uint32_t)p, merged, syms[p], syms[q]};
                    hs_push(hs, it);
                }
            }
            if (next[i] >= 0) {
                int32_t q = next[i];
                uint32_t rank;
                int32_t merged;
                if (merges_find(&m->merges, syms[i], syms[q], &rank, &merged)) {
                    HeapItem it = {(((uint64_t)rank) << 32) | (uint32_t)i, merged, syms[i], syms[q]};
                    hs_push(hs, it);
                }
            }
        }
    }
    size_t w = 0;
    for (int32_t i = 0; i >= 0; i = next[i]) syms[w++] = syms[i];
    hs->syms.len = w;
}

static inline void emit_byte_level_piece(
    const BpeModel *m, const uint8_t *ptr, size_t len, WordCache *cache, I32Buf *out, HeapScratch *hs
) {
    if (len == 0) return;
    if (len == 1) {
        i32_push(out, m->byte_to_id[ptr[0]]);
        return;
    }
    uint64_t h = hash_bytes(ptr, len);
    int32_t direct = vocab_find_direct(&m->vocab, ptr, (uint32_t)len, h);
    if (direct >= 0) {
        i32_push(out, direct);
        return;
    }
    if (len <= WC_MAX_KEY && wc_lookup(cache, ptr, (uint32_t)len, h, out)) return;
    if (len <= 64) {
        int32_t syms[64];
        size_t n = len;
        for (size_t i = 0; i < len; ++i) syms[i] = m->byte_to_id[ptr[i]];
        bpe_short(m, syms, &n);
        wc_store(cache, ptr, (uint32_t)len, h, syms, n);
        if (n == 1) i32_push(out, syms[0]);
        else i32_append(out, syms, n);
    } else {
        i32_reserve(&hs->syms, len);
        hs->syms.len = len;
        for (size_t i = 0; i < len; ++i) hs->syms.data[i] = m->byte_to_id[ptr[i]];
        bpe_heap(m, hs);
        i32_append(out, hs->syms.data, hs->syms.len);
    }
}

static inline bool match_added_at(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    uint8_t b = s[i];
    if (m->has_added_1byte && m->added_1byte[b]) return true;
    if (i + 1 < len) {
        uint8_t b1 = s[i + 1];
        uint32_t pair = (((uint32_t)b) << 8) | b1;
        if (m->added_2byte[pair >> 3] & (1u << (pair & 7))) {
            const uint8_t *arena = m->added_arena.data;
            for (size_t k = 0; k < m->added_count; ++k) {
                uint32_t l = m->added_lits[k].len;
                const uint8_t *lit = arena + m->added_lits[k].offset;
                if (l >= 2 && lit[0] == b && lit[1] == b1 && l <= len - i && bytes_eq(s + i, lit, l)) {
                    return true;
                }
            }
        }
    }
    return false;
}

static inline bool has_added_from(const BpeModel *m, const uint8_t *s, size_t len, size_t start) {
    if (m->added_count == 0) return false;
    if (m->single_added_byte >= 0) {
        uint8_t target = (uint8_t)m->single_added_byte;
        size_t i = start;
        while (i < len) {
            const void *hit = memchr(s + i, target, len - i);
            if (!hit) return false;
            size_t pos = (size_t)((const uint8_t *)hit - s);
            if (match_added_at(m, s, len, pos)) return true;
            i = pos + 1;
        }
        return false;
    }
    for (size_t i = start; i < len; ++i) {
        if (m->added_first[s[i]] && match_added_at(m, s, len, i)) return true;
    }
    return false;
}

static inline int doc_needs_fallback(const BpeModel *m, const uint8_t *s, size_t len, bool check_nfc) {
    bool do_nfc = check_nfc && m->needs_nfc;
    if (!do_nfc && m->single_added_byte >= 0) {
        return has_added_from(m, s, len, 0) ? 1 : 0;
    }
    if (do_nfc && m->single_added_byte >= 0) {
        uint64_t needle = (uint64_t)(uint8_t)m->single_added_byte * 0x0101010101010101ULL;
        size_t i = 0;
        while (i < len) {
            while (i + 8 <= len) {
                uint64_t w;
                memcpy(&w, s + i, 8);
                uint64_t x = w ^ needle;
                if (((w & 0x8080808080808080ULL) == 0) &&
                    ((((x - 0x0101010101010101ULL) & ~x) & 0x8080808080808080ULL) == 0)) {
                    i += 8;
                    continue;
                }
                break;
            }
            if (i >= len) break;
            uint8_t b = s[i];
            if (b < 0x80) {
                if (b == (uint8_t)m->single_added_byte && match_added_at(m, s, len, i)) return 1;
                ++i;
            } else {
                uint32_t cp = 0;
                i += decode_utf8(s + i, len - i, &cp);
                if (cp_raw(m, cp) & FLAG_NFC_UNSAFE) return has_added_from(m, s, len, i) ? 1 : 2;
            }
        }
        return 0;
    }
    if (m->added_count > 0 || do_nfc) {
        size_t i = 0;
        while (i < len) {
            uint8_t f = m->scan_flag[s[i]];
            if (f == 0) { ++i; continue; }
            if ((f & 1) && match_added_at(m, s, len, i)) return 1;
            if (do_nfc && (f & 2)) {
                uint32_t cp = 0;
                i += decode_utf8(s + i, len - i, &cp);
                if (cp_raw(m, cp) & FLAG_NFC_UNSAFE) return has_added_from(m, s, len, i) ? 1 : 2;
            } else {
                ++i;
            }
        }
    }
    return 0;
}

static inline size_t consume_letters(const BpeModel *m, const uint8_t *s, size_t len, size_t cur) {
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) {
            if (ASCII_CLASS[b] < C_LU) break;
            ++cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (!is_letter(cp_class(m, cp))) break;
            cur += step;
        }
    }
    return cur;
}

static inline size_t consume_not_s_l_n(const BpeModel *m, const uint8_t *s, size_t len, size_t cur) {
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) {
            if (ASCII_CLASS[b] != C_OTHER) break;
            ++cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (!is_not_s_l_n(cp_class(m, cp))) break;
            cur += step;
        }
    }
    return cur;
}

static inline size_t match_ws_cl_o200k(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    size_t cur = i, last_rn_end = i, prev_ws_start = i;
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) {
            if (ASCII_CLASS[b] != C_SPACE) break;
            prev_ws_start = cur;
            ++cur;
            if (b == '\r' || b == '\n') last_rn_end = cur;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (cp_class(m, cp) != C_SPACE) break;
            prev_ws_start = cur;
            cur += step;
        }
    }
    if (last_rn_end > i) return last_rn_end;
    if (cur < len && prev_ws_start > i) return prev_ws_start;
    return cur;
}

static inline size_t match_u_star_l_plus(const BpeModel *m, const uint8_t *s, size_t len, size_t p) {
    size_t cur = p, last_l_end = p;
    while (cur < len) {
        uint8_t b = s[cur], c;
        size_t step;
        if (b < 0x80) { c = ASCII_CLASS[b]; step = 1; }
        else { uint32_t cp = 0; step = decode_utf8(s + cur, len - cur, &cp); c = cp_class(m, cp); }
        if (is_upper_like(c)) {
            cur += step;
            if (is_lower_like(c)) last_l_end = cur;
        } else if (c == C_LL) {
            cur += step;
            while (cur < len) {
                uint8_t b2 = s[cur];
                if (b2 < 0x80) { if (ASCII_CLASS[b2] != C_LL) break; ++cur; }
                else {
                    uint32_t cp2 = 0;
                    size_t step2 = decode_utf8(s + cur, len - cur, &cp2);
                    if (!is_lower_like(cp_class(m, cp2))) break;
                    cur += step2;
                }
            }
            return cur;
        } else {
            break;
        }
    }
    return last_l_end;
}

static inline size_t match_u_plus_l_star(const BpeModel *m, const uint8_t *s, size_t len, size_t p) {
    size_t cur = p;
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) { if (ASCII_CLASS[b] != C_LU) break; ++cur; }
        else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (!is_upper_like(cp_class(m, cp))) break;
            cur += step;
        }
    }
    if (cur == p) return p;
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) { if (ASCII_CLASS[b] != C_LL) break; ++cur; }
        else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (!is_lower_like(cp_class(m, cp))) break;
            cur += step;
        }
    }
    return cur;
}

static inline size_t next_piece_cl100k(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    uint8_t b0 = s[i];
    if (b0 < 0x80) {
        if (b0 == ' ' && i + 1 < len && s[i + 1] < 0x80 && ASCII_CLASS[s[i + 1]] >= C_LU) {
            return consume_letters(m, s, len, i + 2);
        }
        uint8_t c0 = ASCII_CLASS[b0];
        if (c0 >= C_LU) return consume_letters(m, s, len, i + 1);
        if (b0 == '\'') {
            size_t clen = match_contraction_ci(s + i, len - i);
            if (clen) return i + clen;
        }
        if (c0 == C_NUM) return i + 1;
        if (b0 != '\r' && b0 != '\n' && i + 1 < len) {
            uint8_t b1 = s[i + 1];
            if (b1 < 0x80) {
                if (ASCII_CLASS[b1] >= C_LU) return consume_letters(m, s, len, i + 2);
            } else {
                uint32_t cp1 = 0;
                size_t n1 = i + 1 + decode_utf8(s + i + 1, len - (i + 1), &cp1);
                if (is_letter(cp_class(m, cp1))) return consume_letters(m, s, len, n1);
            }
        }
        if (b0 == ' ' && i + 1 < len) {
            uint8_t b1 = s[i + 1];
            if (b1 < 0x80) {
                if (ASCII_CLASS[b1] == C_OTHER) {
                    size_t cur = consume_not_s_l_n(m, s, len, i + 2);
                    while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
                    return cur;
                }
            } else {
                uint32_t cp1 = 0;
                size_t n1 = i + 1 + decode_utf8(s + i + 1, len - (i + 1), &cp1);
                if (is_not_s_l_n(cp_class(m, cp1))) {
                    size_t cur = consume_not_s_l_n(m, s, len, n1);
                    while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
                    return cur;
                }
            }
        }
        if (c0 == C_OTHER) {
            size_t cur = consume_not_s_l_n(m, s, len, i + 1);
            while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
            return cur;
        }
        return match_ws_cl_o200k(m, s, len, i);
    }
    uint32_t cp0 = 0;
    size_t n0 = i + decode_utf8(s + i, len - i, &cp0);
    uint8_t c0 = cp_class(m, cp0);
    if (is_letter(c0)) return consume_letters(m, s, len, n0);
    if (c0 == C_NUM) return n0;
    if (is_not_rn_l_n(cp0, c0) && n0 < len) {
        uint32_t cp1 = 0;
        size_t n1 = n0 + decode_utf8(s + n0, len - n0, &cp1);
        if (is_letter(cp_class(m, cp1))) return consume_letters(m, s, len, n1);
    }
    if (is_not_s_l_n(c0)) {
        size_t cur = consume_not_s_l_n(m, s, len, n0);
        while (cur < len && (s[cur] == '\r' || s[cur] == '\n')) ++cur;
        return cur;
    }
    return match_ws_cl_o200k(m, s, len, i);
}

static inline size_t next_piece_o200k_impl(
    const BpeModel *m, const uint8_t *s, size_t len, size_t i, bool with_contractions, int max_digits
) {
    uint8_t b0 = s[i];
    uint32_t cp0;
    size_t n0;
    uint8_t c0;
    if (b0 < 0x80) { cp0 = b0; n0 = i + 1; c0 = ASCII_CLASS[b0]; }
    else { cp0 = 0; n0 = i + decode_utf8(s + i, len - i, &cp0); c0 = cp_class(m, cp0); }
    bool opt_prefix = is_not_rn_l_n(cp0, c0);

    {
        size_t end = 0;
        if (opt_prefix && n0 < len) {
            size_t e = match_u_star_l_plus(m, s, len, n0);
            if (e > n0) end = e;
        }
        if (end == 0) {
            size_t e = match_u_star_l_plus(m, s, len, i);
            if (e > i) end = e;
        }
        if (end > 0) {
            if (with_contractions) end += match_contraction_ci(s + end, len - end);
            return end;
        }
    }
    {
        size_t end = 0;
        if (opt_prefix && n0 < len) {
            size_t e = match_u_plus_l_star(m, s, len, n0);
            if (e > n0) end = e;
        }
        if (end == 0) {
            size_t e = match_u_plus_l_star(m, s, len, i);
            if (e > i) end = e;
        }
        if (end > 0) {
            if (with_contractions) end += match_contraction_ci(s + end, len - end);
            return end;
        }
    }
    if (c0 == C_NUM) {
        size_t cur = n0;
        int count = 1;
        while (count < max_digits && cur < len) {
            uint8_t b = s[cur];
            if (b < 0x80) { if (ASCII_CLASS[b] != C_NUM) break; ++cur; }
            else {
                uint32_t cp = 0;
                size_t step = decode_utf8(s + cur, len - cur, &cp);
                if (cp_class(m, cp) != C_NUM) break;
                cur += step;
            }
            ++count;
        }
        return cur;
    }
    if (cp0 == ' ' && n0 < len) {
        uint32_t cp1 = 0;
        size_t n1 = n0 + decode_utf8(s + n0, len - n0, &cp1);
        if (is_not_s_l_n(cp_class(m, cp1))) {
            size_t cur = consume_not_s_l_n(m, s, len, n1);
            while (cur < len && (s[cur] == '\r' || s[cur] == '\n' || s[cur] == '/')) ++cur;
            return cur;
        }
    }
    if (is_not_s_l_n(c0)) {
        size_t cur = consume_not_s_l_n(m, s, len, n0);
        while (cur < len && (s[cur] == '\r' || s[cur] == '\n' || s[cur] == '/')) ++cur;
        return cur;
    }
    return match_ws_cl_o200k(m, s, len, i);
}

static inline size_t consume_nums(const BpeModel *m, const uint8_t *s, size_t len, size_t cur) {
    while (cur < len) {
        uint8_t b = s[cur];
        if (b < 0x80) { if (ASCII_CLASS[b] != C_NUM) break; ++cur; }
        else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + cur, len - cur, &cp);
            if (cp_class(m, cp) != C_NUM) break;
            cur += step;
        }
    }
    return cur;
}

static inline size_t next_piece_gpt2(const BpeModel *m, const uint8_t *s, size_t len, size_t i) {
    uint32_t cp0 = 0;
    size_t n0 = i + decode_utf8(s + i, len - i, &cp0);
    uint8_t c0 = cp_class(m, cp0);
    if (cp0 == '\'') {
        size_t clen = match_contraction_cs(s + i, len - i);
        if (clen) return i + clen;
    }
    if (cp0 == ' ' && n0 < len) {
        uint32_t cp1 = 0;
        size_t n1 = n0 + decode_utf8(s + n0, len - n0, &cp1);
        uint8_t c1 = cp_class(m, cp1);
        if (is_letter(c1)) return consume_letters(m, s, len, n1);
        if (c1 == C_NUM) return consume_nums(m, s, len, n1);
        if (is_not_s_l_n(c1)) return consume_not_s_l_n(m, s, len, n1);
    }
    if (is_letter(c0)) return consume_letters(m, s, len, n0);
    if (c0 == C_NUM) return consume_nums(m, s, len, n0);
    if (is_not_s_l_n(c0)) return consume_not_s_l_n(m, s, len, n0);
    size_t cur = i, prev_ws = i;
    while (cur < len) {
        uint32_t cp = 0;
        size_t step = decode_utf8(s + cur, len - cur, &cp);
        if (cp_class(m, cp) != C_SPACE) break;
        prev_ws = cur;
        cur += step;
    }
    if (cur < len && prev_ws > i) return prev_ws;
    return cur;
}

static void emit_sp_piece(
    const BpeModel *m, const uint8_t *s, size_t len, WordCache *cache, I32Buf *out, HeapScratch *hs
) {
    if (len == 0) return;
    uint64_t h = 0;
    if (len <= WC_MAX_KEY) {
        h = hash_bytes(s, len);
        if (wc_lookup(cache, s, (uint32_t)len, h, out)) return;
    }
    hs->syms.len = 0;
    i32_reserve(&hs->syms, len);
    size_t i = 0;
    while (i < len) {
        uint8_t b = s[i];
        if (b < 0x80) {
            int32_t id = m->sp_ascii_to_id[b];
            if (id >= 0) {
                i32_push(&hs->syms, id);
            } else if (b == ' ' && m->byte_fallback) {
                i32_push(&hs->syms, m->byte_to_id[0xE2]);
                i32_push(&hs->syms, m->byte_to_id[0x96]);
                i32_push(&hs->syms, m->byte_to_id[0x81]);
            } else if (m->byte_fallback) {
                i32_push(&hs->syms, m->byte_to_id[b]);
            } else if (m->unk_id >= 0) {
                if (!m->fuse_unk || hs->syms.len == 0 || hs->syms.data[hs->syms.len - 1] != m->unk_id) {
                    i32_push(&hs->syms, m->unk_id);
                }
            }
            ++i;
            continue;
        }
        uint32_t cp = 0;
        size_t step = decode_utf8(s + i, len - i, &cp);
        int32_t id = vocab_find(&m->vocab, s + i, (uint32_t)step, hash_bytes(s + i, step));
        if (id >= 0) {
            i32_push(&hs->syms, id);
        } else if (m->byte_fallback) {
            for (size_t k = 0; k < step; ++k) i32_push(&hs->syms, m->byte_to_id[s[i + k]]);
        } else if (m->unk_id >= 0) {
            if (!m->fuse_unk || hs->syms.len == 0 || hs->syms.data[hs->syms.len - 1] != m->unk_id) {
                i32_push(&hs->syms, m->unk_id);
            }
        }
        i += step;
    }
    size_t n = hs->syms.len;
    if (n <= 64) {
        bpe_short(m, hs->syms.data, &n);
        hs->syms.len = n;
    } else {
        bpe_heap(m, hs);
        n = hs->syms.len;
    }
    if (len <= WC_MAX_KEY && n > 0) wc_store(cache, s, (uint32_t)len, h, hs->syms.data, n);
    if (n == 1) i32_push(out, hs->syms.data[0]);
    else if (n > 1) i32_append(out, hs->syms.data, n);
}

static void encode_doc(
    const BpeModel *m, const uint8_t *s, size_t len, WordCache *cache, I32Buf *out, HeapScratch *hs
) {
    if (!m->is_byte_level) {
        if (m->sp_ascii_to_id[' '] < 0) {
            emit_sp_piece(m, s, len, cache, out, hs);
            return;
        }
        size_t start = 0, i = 1;
        while (i < len) {
            const void *hit = memchr(s + i, ' ', len - i);
            if (!hit) break;
            size_t pos = (size_t)((const uint8_t *)hit - s);
            uint8_t prev = s[pos - 1];
            if (prev < 0x80 && m->sp_break_before_space[prev]) {
                emit_sp_piece(m, s + start, pos - start, cache, out, hs);
                start = pos;
            }
            i = pos + 1;
        }
        emit_sp_piece(m, s + start, len - start, cache, out, hs);
        return;
    }
    if (m->regex_kind == REGEX_NONE) {
        emit_byte_level_piece(m, s, len, cache, out, hs);
        return;
    }
    size_t i = 0;
    if (m->regex_kind == REGEX_CL100K) {
        while (i < len) {
            size_t end = next_piece_cl100k(m, s, len, i);
            emit_byte_level_piece(m, s + i, end - i, cache, out, hs);
            i = end;
        }
    } else if (m->regex_kind == REGEX_O200K) {
        while (i < len) {
            size_t end = next_piece_o200k_impl(m, s, len, i, true, 3);
            emit_byte_level_piece(m, s + i, end - i, cache, out, hs);
            i = end;
        }
    } else if (m->regex_kind == REGEX_TEKKEN) {
        while (i < len) {
            size_t end = next_piece_o200k_impl(m, s, len, i, false, 1);
            emit_byte_level_piece(m, s + i, end - i, cache, out, hs);
            i = end;
        }
    } else if (m->regex_kind == REGEX_GPT2) {
        while (i < len) {
            size_t end = next_piece_gpt2(m, s, len, i);
            emit_byte_level_piece(m, s + i, end - i, cache, out, hs);
            i = end;
        }
    }
}

/* Parallel canonical-vocab marker. */
typedef struct { BpeModel *m; int32_t nt; } MarkCtx;

static void mark_canonical_worker(int32_t tid, void *arg) {
    MarkCtx *ctx = (MarkCtx *)arg;
    BpeModel *m = ctx->m;
    size_t nslots = m->vocab.cap;
    size_t start = (nslots * (size_t)tid) / (size_t)ctx->nt;
    size_t end = (nslots * (size_t)(tid + 1)) / (size_t)ctx->nt;
    HeapScratch hs;
    hs_init(&hs);
    for (size_t idx = start; idx < end; ++idx) {
        VocabSlot *s = &m->vocab.slots[idx];
        if (s->hash32 == 0) continue;
        uint32_t len = s->len_flags & LEN_MASK;
        if (len == 0) continue;
        if (len == 1) {
            if (m->byte_to_id[m->vocab.arena.data[s->offset]] == s->id) s->len_flags |= CANONICAL_BIT;
            continue;
        }
        const uint8_t *ptr = m->vocab.arena.data + s->offset;
        if (len <= 64) {
            int32_t syms[64];
            size_t n = len;
            for (size_t i = 0; i < len; ++i) syms[i] = m->byte_to_id[ptr[i]];
            bpe_short(m, syms, &n);
            if (n == 1 && syms[0] == s->id) s->len_flags |= CANONICAL_BIT;
        } else {
            i32_reserve(&hs.syms, len);
            hs.syms.len = len;
            for (size_t i = 0; i < len; ++i) hs.syms.data[i] = m->byte_to_id[ptr[i]];
            bpe_heap(m, &hs);
            if (hs.syms.len == 1 && hs.syms.data[0] == s->id) s->len_flags |= CANONICAL_BIT;
        }
    }
    hs_free(&hs);
}

void bpe_destroy(void *handle) {
    if (!handle) return;
    BpeModel *m = (BpeModel *)handle;
    vocab_free(&m->vocab);
    merges_free(&m->merges);
    free(m->uclass);
    u8_free(&m->added_arena);
    free(m->added_lits);
    free(m);
}

/* Parse tokenizer.json directly; verifies model BPE fields and added_tokens flags inline without Python json.loads. */
void *bpe_create(
    const char *json_str,
    size_t json_len,
    const uint8_t *uclass_table,
    int regex_kind,
    int is_byte_level,
    int needs_nfc,
    int num_threads
) {
    pthread_once(&g_bl_once, init_byte_level_inv);
    BpeModel *m = (BpeModel *)calloc(1, sizeof(BpeModel));
    m->uclass = (uint8_t *)malloc(0x110000);
    memcpy(m->uclass, uclass_table, 0x110000);
    m->regex_kind = regex_kind;
    m->is_byte_level = is_byte_level != 0;
    m->needs_nfc = needs_nfc != 0;
    m->single_added_byte = -1;
    m->unk_id = -1;
    for (int i = 0; i < 256; ++i) m->byte_to_id[i] = -1;
    for (int i = 0; i < 128; ++i) m->sp_ascii_to_id[i] = -1;

    JsonCursor cur = {json_str, json_len, 0};
    jc_skip_ws(&cur);
    if (cur.pos >= cur.len || cur.s[cur.pos++] != '{') { bpe_destroy(m); return NULL; }

    size_t merges_pos = 0;
    bool has_merges = false, has_vocab = false, is_bpe = false, has_unk_token = false;
    U8Buf key = {0}, val = {0}, tok_a = {0}, tok_b = {0}, dec_a = {0}, dec_b = {0}, merged_b = {0}, unk_str = {0};

    bool ok = true;
    while (ok && cur.pos < cur.len) {
        jc_skip_ws(&cur);
        if (cur.pos >= cur.len || cur.s[cur.pos] == '}') break;
        if (!jc_parse_string(&cur, &key)) { ok = false; break; }
        jc_skip_ws(&cur);
        if (cur.pos >= cur.len || cur.s[cur.pos++] != ':') { ok = false; break; }
        jc_skip_ws(&cur);

        if (buf_eq_lit(&key, "added_tokens")) {
            if (cur.pos >= cur.len || cur.s[cur.pos++] != '[') { ok = false; break; }
            while (ok && cur.pos < cur.len) {
                jc_skip_ws(&cur);
                if (cur.pos >= cur.len || cur.s[cur.pos] == ']') { ++cur.pos; break; }
                if (cur.s[cur.pos++] != '{') { ok = false; break; }
                val.len = 0;
                while (ok && cur.pos < cur.len) {
                    jc_skip_ws(&cur);
                    if (cur.pos >= cur.len || cur.s[cur.pos] == '}') { ++cur.pos; break; }
                    U8Buf ak = {0};
                    if (!jc_parse_string(&cur, &ak)) { u8_free(&ak); ok = false; break; }
                    jc_skip_ws(&cur);
                    if (cur.pos >= cur.len || cur.s[cur.pos++] != ':') { u8_free(&ak); ok = false; break; }
                    if (buf_eq_lit(&ak, "content")) {
                        if (!jc_parse_string(&cur, &val)) ok = false;
                    } else if (buf_eq_lit(&ak, "single_word") || buf_eq_lit(&ak, "lstrip") ||
                               buf_eq_lit(&ak, "rstrip") || buf_eq_lit(&ak, "normalized")) {
                        bool flag = false;
                        if (!jc_parse_bool(&cur, &flag) || flag) ok = false;
                    } else {
                        if (!jc_skip_value(&cur)) ok = false;
                    }
                    u8_free(&ak);
                    jc_skip_ws(&cur);
                    if (cur.pos < cur.len && cur.s[cur.pos] == ',') ++cur.pos;
                }
                if (ok && val.len > 0) {
                    uint8_t b0 = val.data[0];
                    m->added_first[b0] = 1;
                    if (val.len == 1) {
                        m->added_1byte[b0] = 1;
                        m->has_added_1byte = true;
                    } else {
                        uint32_t pair = (((uint32_t)b0) << 8) | val.data[1];
                        m->added_2byte[pair >> 3] |= (uint8_t)(1u << (pair & 7));
                    }
                    if (m->added_count >= m->added_cap) {
                        size_t nc = m->added_cap ? m->added_cap * 2 : 64;
                        m->added_lits = (AddedLit *)realloc(m->added_lits, nc * sizeof(AddedLit));
                        m->added_cap = nc;
                    }
                    m->added_lits[m->added_count].offset = (uint32_t)m->added_arena.len;
                    m->added_lits[m->added_count].len = (uint32_t)val.len;
                    ++m->added_count;
                    u8_append(&m->added_arena, val.data, val.len);
                }
                jc_skip_ws(&cur);
                if (cur.pos < cur.len && cur.s[cur.pos] == ',') ++cur.pos;
            }
        } else if (buf_eq_lit(&key, "model")) {
            if (cur.pos >= cur.len || cur.s[cur.pos++] != '{') { ok = false; break; }
            while (ok && cur.pos < cur.len) {
                jc_skip_ws(&cur);
                if (cur.pos >= cur.len || cur.s[cur.pos] == '}') { ++cur.pos; break; }
                U8Buf mk = {0};
                if (!jc_parse_string(&cur, &mk)) { u8_free(&mk); ok = false; break; }
                jc_skip_ws(&cur);
                if (cur.pos >= cur.len || cur.s[cur.pos++] != ':') { u8_free(&mk); ok = false; break; }
                jc_skip_ws(&cur);
                if (buf_eq_lit(&mk, "type")) {
                    if (!jc_parse_string(&cur, &val) || !buf_eq_lit(&val, "BPE")) ok = false;
                    else is_bpe = true;
                } else if (buf_eq_lit(&mk, "dropout")) {
                    if (!jc_is_null(&cur)) ok = false;
                } else if (buf_eq_lit(&mk, "continuing_subword_prefix") || buf_eq_lit(&mk, "end_of_word_suffix")) {
                    if (!jc_is_null(&cur)) {
                        if (!jc_parse_string(&cur, &val) || val.len != 0) ok = false;
                    }
                } else if (buf_eq_lit(&mk, "unk_token")) {
                    if (!jc_is_null(&cur)) {
                        if (!jc_parse_string(&cur, &unk_str)) ok = false;
                        else has_unk_token = true;
                    }
                } else if (buf_eq_lit(&mk, "ignore_merges")) {
                    if (!jc_is_null(&cur) && !jc_parse_bool(&cur, &m->ignore_merges)) ok = false;
                } else if (buf_eq_lit(&mk, "byte_fallback")) {
                    if (!jc_is_null(&cur) && !jc_parse_bool(&cur, &m->byte_fallback)) ok = false;
                } else if (buf_eq_lit(&mk, "fuse_unk")) {
                    if (!jc_is_null(&cur) && !jc_parse_bool(&cur, &m->fuse_unk)) ok = false;
                } else if (buf_eq_lit(&mk, "vocab")) {
                    if (cur.pos >= cur.len || cur.s[cur.pos++] != '{') { ok = false; }
                    else {
                        size_t est = json_len / 48;
                        if (est < 2048) est = 2048;
                        if (est > (1u << 19)) est = 1u << 19;
                        vocab_init(&m->vocab, est, json_len / 5);
                        while (ok && cur.pos < cur.len) {
                            jc_skip_ws(&cur);
                            if (cur.pos >= cur.len || cur.s[cur.pos] == '}') { ++cur.pos; break; }
                            if (!jc_parse_string(&cur, &val)) { ok = false; break; }
                            jc_skip_ws(&cur);
                            if (cur.pos >= cur.len || cur.s[cur.pos++] != ':') { ok = false; break; }
                            int64_t tid = 0;
                            if (!jc_parse_int(&cur, &tid)) { ok = false; break; }
                            if (m->is_byte_level) {
                                if (decode_byte_level(val.data, val.len, &dec_a)) {
                                    vocab_insert(&m->vocab, dec_a.data, (uint32_t)dec_a.len, (int32_t)tid);
                                    if (dec_a.len == 1) m->byte_to_id[dec_a.data[0]] = (int32_t)tid;
                                }
                            } else {
                                vocab_insert(&m->vocab, val.data, (uint32_t)val.len, (int32_t)tid);
                                if (val.len == 6 && val.data[0] == '<' && val.data[1] == '0' &&
                                    val.data[2] == 'x' && val.data[5] == '>') {
                                    int hi = hex_val((char)val.data[3]), lo = hex_val((char)val.data[4]);
                                    if (hi >= 0 && lo >= 0) m->byte_to_id[(hi << 4) | lo] = (int32_t)tid;
                                }
                            }
                            jc_skip_ws(&cur);
                            if (cur.pos < cur.len && cur.s[cur.pos] == ',') ++cur.pos;
                        }
                        has_vocab = true;
                    }
                } else if (buf_eq_lit(&mk, "merges")) {
                    merges_pos = cur.pos;
                    has_merges = true;
                    if (!jc_skip_value(&cur)) ok = false;
                } else {
                    if (!jc_skip_value(&cur)) ok = false;
                }
                u8_free(&mk);
                jc_skip_ws(&cur);
                if (cur.pos < cur.len && cur.s[cur.pos] == ',') ++cur.pos;
            }
        } else {
            if (!jc_skip_value(&cur)) { ok = false; break; }
        }
        jc_skip_ws(&cur);
        if (cur.pos < cur.len && cur.s[cur.pos] == ',') ++cur.pos;
    }

    if (!ok || !is_bpe || !has_vocab || !has_merges) goto fail;
    if (m->is_byte_level || m->byte_fallback) {
        for (int b = 0; b < 256; ++b) {
            if (m->byte_to_id[b] < 0) goto fail;
        }
    }
    if (has_unk_token) {
        m->unk_id = vocab_find(&m->vocab, unk_str.data, (uint32_t)unk_str.len, hash_bytes(unk_str.data, unk_str.len));
    }

    {
        int first_count = 0, last_first = -1;
        for (int b = 0; b < 256; ++b) {
            uint8_t f = 0;
            if (m->added_first[b]) { f |= 1; ++first_count; last_first = b; }
            if (m->needs_nfc && b >= 0x80) f |= 2;
            m->scan_flag[b] = f;
        }
        if (first_count == 1 && last_first < 0x80) m->single_added_byte = last_first;
    }

    if (!m->is_byte_level) {
        static const uint8_t SPIECE[3] = {0xE2, 0x96, 0x81};
        for (int b = 0; b < 128; ++b) {
            if (b == ' ') {
                m->sp_ascii_to_id[b] = vocab_find(&m->vocab, SPIECE, 3, hash_bytes(SPIECE, 3));
            } else {
                uint8_t ch = (uint8_t)b;
                m->sp_ascii_to_id[b] = vocab_find(&m->vocab, &ch, 1, hash_bytes(&ch, 1));
            }
            if (b != ' ' && m->sp_ascii_to_id[b] >= 0) m->sp_break_before_space[b] = 1;
        }
    }

    {
        JsonCursor mcur = {json_str, json_len, merges_pos};
        jc_skip_ws(&mcur);
        if (mcur.pos >= mcur.len || mcur.s[mcur.pos++] != '[') goto fail;
        size_t est_m = m->vocab.count * 2;
        if (est_m < 2048) est_m = 2048;
        if (est_m > (1u << 20)) est_m = 1u << 20;
        merges_init(&m->merges, est_m);
        uint32_t rank = 0;
        while (mcur.pos < mcur.len) {
            jc_skip_ws(&mcur);
            if (mcur.pos >= mcur.len || mcur.s[mcur.pos] == ']') break;
            if (mcur.s[mcur.pos] == '[') {
                ++mcur.pos;
                if (!jc_parse_string(&mcur, &tok_a)) goto fail;
                jc_skip_ws(&mcur);
                if (mcur.pos >= mcur.len || mcur.s[mcur.pos++] != ',') goto fail;
                if (!jc_parse_string(&mcur, &tok_b)) goto fail;
                jc_skip_ws(&mcur);
                if (mcur.pos >= mcur.len || mcur.s[mcur.pos++] != ']') goto fail;
            } else {
                if (!jc_parse_string(&mcur, &val)) goto fail;
                const uint8_t *sp = (const uint8_t *)memchr(val.data, ' ', val.len);
                if (!sp) goto fail;
                size_t sp_idx = (size_t)(sp - val.data);
                tok_a.len = 0;
                tok_b.len = 0;
                u8_append(&tok_a, val.data, sp_idx);
                u8_append(&tok_b, val.data + sp_idx + 1, val.len - sp_idx - 1);
            }
            const U8Buf *pa_buf = &tok_a, *pb_buf = &tok_b;
            bool pair_ok = true;
            if (m->is_byte_level) {
                pair_ok = decode_byte_level(tok_a.data, tok_a.len, &dec_a) &&
                          decode_byte_level(tok_b.data, tok_b.len, &dec_b);
                pa_buf = &dec_a;
                pb_buf = &dec_b;
            }
            if (pair_ok) {
                int32_t ida = vocab_find(&m->vocab, pa_buf->data, (uint32_t)pa_buf->len, hash_bytes(pa_buf->data, pa_buf->len));
                int32_t idb = vocab_find(&m->vocab, pb_buf->data, (uint32_t)pb_buf->len, hash_bytes(pb_buf->data, pb_buf->len));
                if (ida >= 0 && idb >= 0) {
                    merged_b.len = 0;
                    u8_append(&merged_b, pa_buf->data, pa_buf->len);
                    u8_append(&merged_b, pb_buf->data, pb_buf->len);
                    int32_t idm = vocab_find(
                        &m->vocab, merged_b.data, (uint32_t)merged_b.len, hash_bytes(merged_b.data, merged_b.len)
                    );
                    if (idm >= 0) {
                        merges_insert(&m->merges, ida, idb, rank, idm);
                        if (!m->is_byte_level && pa_buf->len > 0 && pb_buf->len >= 3 &&
                            pb_buf->data[0] == 0xE2 && pb_buf->data[1] == 0x96 && pb_buf->data[2] == 0x81) {
                            uint8_t last_b = pa_buf->data[pa_buf->len - 1];
                            if (last_b < 0x80) m->sp_break_before_space[last_b] = 0;
                        }
                    }
                }
            }
            ++rank;
            jc_skip_ws(&mcur);
            if (mcur.pos < mcur.len && mcur.s[mcur.pos] == ',') ++mcur.pos;
        }
    }

    if (m->is_byte_level) {
        if (m->ignore_merges) {
            for (size_t i = 0; i < m->vocab.cap; ++i) {
                if (m->vocab.slots[i].hash32 != 0) m->vocab.slots[i].len_flags |= CANONICAL_BIT;
            }
        } else {
            int32_t nt = num_threads < 1 ? 1 : (num_threads > 16 ? 16 : num_threads);
            MarkCtx mctx = {m, nt};
            run_parallel(nt, mark_canonical_worker, &mctx);
        }
    }

    u8_free(&key); u8_free(&val); u8_free(&tok_a); u8_free(&tok_b);
    u8_free(&dec_a); u8_free(&dec_b); u8_free(&merged_b); u8_free(&unk_str);
    return m;

fail:
    u8_free(&key); u8_free(&val); u8_free(&tok_a); u8_free(&tok_b);
    u8_free(&dec_a); u8_free(&dec_b); u8_free(&merged_b); u8_free(&unk_str);
    bpe_destroy(m);
    return NULL;
}

/* Tokenization result & parallel execution. */
typedef struct {
    I32Buf values;
    int32_t *lengths;
    size_t num_rows;
    I64Buf fallbacks;
    U8Buf fallback_reasons;
} TokChunk;

typedef struct {
    int64_t num_docs;
    int64_t native_tokens;
    TokChunk *chunks;
    size_t num_chunks;
    I64Buf fallback_indices;
    U8Buf fallback_reasons;
} TokenizeRunResult;

typedef struct {
    const BpeModel *m;
    int64_t num_rows;
    const void *offsets_ptr;
    int offsets_is_i64;
    int64_t array_offset;
    const uint8_t *data_ptr;
    const uint8_t *validity_ptr;
    int32_t cap;
    bool add_eos;
    int32_t eos_id;
    bool check_nfc;
    int64_t chunk_size;
    int64_t num_chunks;
    TokChunk *chunks;
    _Atomic int64_t next_chunk;
} EncodeCtx;

static inline int64_t enc_get_off(const EncodeCtx *ctx, int64_t idx) {
    if (ctx->offsets_is_i64) return ((const int64_t *)ctx->offsets_ptr)[idx + ctx->array_offset];
    return ((const int32_t *)ctx->offsets_ptr)[idx + ctx->array_offset];
}

static inline bool enc_is_valid(const EncodeCtx *ctx, int64_t idx) {
    if (!ctx->validity_ptr) return true;
    int64_t bit = idx + ctx->array_offset;
    return (ctx->validity_ptr[bit >> 3] & (1u << (bit & 7))) != 0;
}

static void encode_worker(int32_t tid, void *arg) {
    (void)tid;
    EncodeCtx *ctx = (EncodeCtx *)arg;
    WordCache cache;
    HeapScratch hs;
    wc_init(&cache);
    hs_init(&hs);
    while (true) {
        int64_t cid = atomic_fetch_add_explicit(&ctx->next_chunk, 1, memory_order_relaxed);
        if (cid >= ctx->num_chunks) break;
        int64_t start_row = cid * ctx->chunk_size;
        int64_t end_row = start_row + ctx->chunk_size;
        if (end_row > ctx->num_rows) end_row = ctx->num_rows;
        TokChunk *out = &ctx->chunks[cid];
        out->num_rows = (size_t)(end_row - start_row);
        out->lengths = (int32_t *)malloc(out->num_rows * sizeof(int32_t));
        int64_t est_bytes = enc_get_off(ctx, end_row) - enc_get_off(ctx, start_row);
        i32_reserve(&out->values, (size_t)(est_bytes / 3 + (end_row - start_row) * 2 + 64));

        for (int64_t r = start_row; r < end_row; ++r) {
            int64_t s0 = enc_get_off(ctx, r);
            int64_t s1 = enc_get_off(ctx, r + 1);
            if (!enc_is_valid(ctx, r) || s1 <= s0) {
                out->lengths[r - start_row] = -1;
                continue;
            }
            const uint8_t *ptr = ctx->data_ptr + s0;
            size_t slen = (size_t)(s1 - s0);
            int fb = doc_needs_fallback(ctx->m, ptr, slen, ctx->check_nfc);
            if (fb != 0) {
                out->lengths[r - start_row] = -2;
                i64_push(&out->fallbacks, r);
                u8_push(&out->fallback_reasons, (uint8_t)fb);
                continue;
            }
            size_t before = out->values.len;
            encode_doc(ctx->m, ptr, slen, &cache, &out->values, &hs);
            size_t doc_len = out->values.len - before;
            if (ctx->cap >= 0 && doc_len > (size_t)ctx->cap) {
                doc_len = (size_t)ctx->cap;
                out->values.len = before + doc_len;
            }
            if (ctx->add_eos) {
                i32_push(&out->values, ctx->eos_id);
                ++doc_len;
            }
            out->lengths[r - start_row] = (doc_len == 0) ? -1 : (int32_t)doc_len;
        }
    }
    wc_free(&cache);
    hs_free(&hs);
}

void *bpe_encode_arrow(
    void *handle,
    int64_t num_rows,
    const void *offsets_ptr,
    int offsets_is_i64,
    int64_t array_offset,
    const uint8_t *data_ptr,
    const uint8_t *validity_ptr,
    int32_t max_length,
    int truncate,
    int append_eos,
    int32_t eos_id,
    int check_nfc,
    int32_t num_threads
) {
    TokenizeRunResult *res = (TokenizeRunResult *)calloc(1, sizeof(TokenizeRunResult));
    if (num_rows <= 0) return res;
    int64_t chunk_size = 256;
    int64_t num_chunks = (num_rows + chunk_size - 1) / chunk_size;
    int32_t nthreads = num_threads < 1 ? 1 : (num_threads > num_chunks ? (int32_t)num_chunks : num_threads);
    res->chunks = (TokChunk *)calloc((size_t)num_chunks, sizeof(TokChunk));
    res->num_chunks = (size_t)num_chunks;

    bool add_eos = (append_eos != 0 && eos_id >= 0);
    int32_t cap = (truncate != 0) ? (add_eos ? max_length - 1 : max_length) : -1;
    EncodeCtx ctx = {
        (const BpeModel *)handle, num_rows, offsets_ptr, offsets_is_i64, array_offset,
        data_ptr, validity_ptr, cap, add_eos, eos_id, check_nfc != 0,
        chunk_size, num_chunks, res->chunks, 0
    };
    atomic_init(&ctx.next_chunk, 0);
    run_parallel(nthreads, encode_worker, &ctx);

    int64_t kept_rows = 0, native_toks = 0;
    for (size_t cid = 0; cid < res->num_chunks; ++cid) {
        TokChunk *c = &res->chunks[cid];
        native_toks += (int64_t)c->values.len;
        for (size_t i = 0; i < c->num_rows; ++i) {
            if (c->lengths[i] != -1) ++kept_rows;
        }
        for (size_t i = 0; i < c->fallbacks.len; ++i) {
            i64_push(&res->fallback_indices, c->fallbacks.data[i]);
            u8_push(&res->fallback_reasons, c->fallback_reasons.data[i]);
        }
    }
    res->num_docs = kept_rows;
    res->native_tokens = native_toks;
    return res;
}

int64_t tok_result_num_docs(void *r) { return ((TokenizeRunResult *)r)->num_docs; }
int64_t tok_result_total_tokens(void *r) { return ((TokenizeRunResult *)r)->native_tokens; }
int64_t tok_result_num_fallbacks(void *r) { return (int64_t)((TokenizeRunResult *)r)->fallback_indices.len; }
const int64_t *tok_result_fallbacks(void *r) { return ((TokenizeRunResult *)r)->fallback_indices.data; }
const uint8_t *tok_result_fallback_reasons(void *r) { return ((TokenizeRunResult *)r)->fallback_reasons.data; }

typedef struct {
    const TokenizeRunResult *res;
    const int64_t *chunk_dst_off;
    const int64_t *chunk_fb_start;
    int64_t fb_count;
    const int64_t *fb_offsets;
    const int32_t *fb_values;
    int32_t *out_values;
    int32_t nthreads;
} TokMatCtx;

static void tok_mat_worker(int32_t tid, void *arg) {
    TokMatCtx *ctx = (TokMatCtx *)arg;
    for (size_t cid = (size_t)tid; cid < ctx->res->num_chunks; cid += (size_t)ctx->nthreads) {
        const TokChunk *chunk = &ctx->res->chunks[cid];
        int32_t *dst = ctx->out_values + ctx->chunk_dst_off[cid];
        if (ctx->chunk_fb_start[cid] == ctx->chunk_fb_start[cid + 1]) {
            if (chunk->values.len > 0) memcpy(dst, chunk->values.data, chunk->values.len * sizeof(int32_t));
        } else {
            const int32_t *src = chunk->values.data;
            size_t src_pos = 0, pending = 0;
            int64_t k = ctx->chunk_fb_start[cid];
            for (size_t i = 0; i < chunk->num_rows; ++i) {
                int32_t l = chunk->lengths[i];
                if (l == -1) continue;
                if (l == -2) {
                    if (pending > 0) {
                        memcpy(dst, src + src_pos, pending * sizeof(int32_t));
                        dst += pending;
                        src_pos += pending;
                        pending = 0;
                    }
                    int64_t f0 = (k < ctx->fb_count) ? ctx->fb_offsets[k] : 0;
                    int64_t f1 = (k < ctx->fb_count) ? ctx->fb_offsets[k + 1] : 0;
                    ++k;
                    if (f1 > f0) {
                        size_t n = (size_t)(f1 - f0);
                        memcpy(dst, ctx->fb_values + f0, n * sizeof(int32_t));
                        dst += n;
                    }
                } else if (l > 0) {
                    pending += (size_t)l;
                }
            }
            if (pending > 0) memcpy(dst, src + src_pos, pending * sizeof(int32_t));
        }
    }
}

int64_t tok_result_materialize(
    void *r_ptr,
    int64_t fb_count,
    const int64_t *fb_offsets,
    const int32_t *fb_values,
    int64_t *out_offsets,
    int32_t *out_values,
    int32_t num_threads
) {
    const TokenizeRunResult *res = (const TokenizeRunResult *)r_ptr;
    size_t nc = res->num_chunks;
    int64_t *chunk_dst_off = (int64_t *)calloc(nc + 1, sizeof(int64_t));
    int64_t *chunk_fb_start = (int64_t *)calloc(nc + 1, sizeof(int64_t));

    int64_t out_row = 0, tok_cursor = 0, fb_k = 0;
    out_offsets[0] = 0;
    for (size_t cid = 0; cid < nc; ++cid) {
        chunk_dst_off[cid] = tok_cursor;
        chunk_fb_start[cid] = fb_k;
        const TokChunk *c = &res->chunks[cid];
        for (size_t i = 0; i < c->num_rows; ++i) {
            int32_t l = c->lengths[i];
            if (l == -1) continue;
            if (l == -2) {
                int64_t flen = (fb_k < fb_count) ? (fb_offsets[fb_k + 1] - fb_offsets[fb_k]) : 0;
                ++fb_k;
                if (flen <= 0) continue;
                tok_cursor += flen;
                out_offsets[++out_row] = tok_cursor;
            } else if (l > 0) {
                tok_cursor += l;
                out_offsets[++out_row] = tok_cursor;
            }
        }
    }
    chunk_dst_off[nc] = tok_cursor;
    chunk_fb_start[nc] = fb_k;

    int32_t nt = num_threads < 1 ? 1 : (num_threads > (int32_t)nc ? (int32_t)nc : num_threads);
    if (tok_cursor < 100000) nt = 1;
    TokMatCtx ctx = {res, chunk_dst_off, chunk_fb_start, fb_count, fb_offsets, fb_values, out_values, nt};
    run_parallel(nt, tok_mat_worker, &ctx);
    free(chunk_dst_off);
    free(chunk_fb_start);
    return out_row;
}

void tok_result_destroy(void *r_ptr) {
    if (!r_ptr) return;
    TokenizeRunResult *res = (TokenizeRunResult *)r_ptr;
    for (size_t i = 0; i < res->num_chunks; ++i) {
        i32_free(&res->chunks[i].values);
        free(res->chunks[i].lengths);
        i64_free(&res->chunks[i].fallbacks);
        u8_free(&res->chunks[i].fallback_reasons);
    }
    free(res->chunks);
    i64_free(&res->fallback_indices);
    u8_free(&res->fallback_reasons);
    free(res);
}

/* Parallel exact-parity TRL BFD / BFD-split packer with O(N) stable counting sort & intrusive FIFO bin lists. */
typedef struct {
    int32_t *row_lengths;
    int32_t *sl_counts;
    size_t num_rows;
    int32_t *sl_vals;
    size_t total_sl;
    uint8_t **col_bytes;
    size_t *col_byte_lens;
} PackedBatch;

typedef struct {
    int64_t num_rows;
    int64_t total_tokens;
    int64_t total_seq_lengths;
    int32_t num_cols;
    int32_t *elem_sizes;
    PackedBatch *batches;
    size_t num_batches;
} PackedRunResult;

typedef struct {
    int64_t row;
    int32_t offset_in_row;
    int32_t len;
} Frag;

typedef struct {
    int64_t num_rows;
    int32_t seq_length;
    int32_t batch_size;
    int32_t split_overflow;
    int32_t num_cols;
    const void *const *col_offsets;
    const int32_t *col_offsets_is_i64;
    const int64_t *col_array_offsets;
    const void *const *col_values;
    const int32_t *col_elem_sizes;
    PackedRunResult *res;
    _Atomic int64_t next_batch;
} PackCtx;

static inline int64_t pack_get_off(const PackCtx *ctx, int32_t col, int64_t row) {
    int64_t idx = row + ctx->col_array_offsets[col];
    if (ctx->col_offsets_is_i64[col]) return ((const int64_t *)ctx->col_offsets[col])[idx];
    return ((const int32_t *)ctx->col_offsets[col])[idx];
}

static inline void seg_add(int32_t *tree, int32_t n, int32_t val) {
    int32_t idx = val + n;
    tree[idx] = val;
    for (idx >>= 1; idx > 0; idx >>= 1) {
        int32_t a = tree[idx << 1], b = tree[(idx << 1) | 1];
        tree[idx] = a > b ? a : b;
    }
}

static inline void seg_remove(int32_t *tree, int32_t n, int32_t val) {
    int32_t idx = val + n;
    tree[idx] = -1;
    for (idx >>= 1; idx > 0; idx >>= 1) {
        int32_t a = tree[idx << 1], b = tree[(idx << 1) | 1];
        tree[idx] = a > b ? a : b;
    }
}

static inline int32_t seg_search(const int32_t *tree, int32_t n, int32_t target) {
    int32_t idx = 1;
    while (idx < n) {
        int32_t left = idx << 1;
        idx = (tree[left] >= target) ? left : (left | 1);
    }
    return tree[idx];
}

static void pack_worker(int32_t tid, void *arg) {
    (void)tid;
    PackCtx *ctx = (PackCtx *)arg;
    const int32_t S = ctx->seq_length;
    int32_t seg_n = 1;
    while (seg_n <= S) seg_n <<= 1;
    int32_t *tree = (int32_t *)malloc((size_t)(2 * seg_n) * sizeof(int32_t));
    for (int32_t i = 0; i < 2 * seg_n; ++i) tree[i] = -1;

    int32_t *len_count = (int32_t *)calloc((size_t)(S + 1), sizeof(int32_t));
    int32_t *len_pos = (int32_t *)malloc((size_t)(S + 1) * sizeof(int32_t));
    int32_t *sp_head = (int32_t *)malloc((size_t)(S + 1) * sizeof(int32_t));
    int32_t *sp_tail = (int32_t *)malloc((size_t)(S + 1) * sizeof(int32_t));
    for (int32_t i = 0; i <= S; ++i) sp_head[i] = sp_tail[i] = -1;

    size_t frag_cap = (size_t)ctx->batch_size + 64;
    Frag *frags = (Frag *)malloc(frag_cap * sizeof(Frag));
    int32_t *order = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *bin_next = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *bin_len = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *bin_cnt = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *bin_fhead = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *bin_ftail = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *frag_next = (int32_t *)malloc(frag_cap * sizeof(int32_t));
    int32_t *touched_sp = (int32_t *)malloc(frag_cap * sizeof(int32_t));

    while (true) {
        int64_t bid = atomic_fetch_add_explicit(&ctx->next_batch, 1, memory_order_relaxed);
        if (bid >= (int64_t)ctx->res->num_batches) break;
        int64_t r_start = bid * ctx->batch_size;
        int64_t r_end = r_start + ctx->batch_size;
        if (r_end > ctx->num_rows) r_end = ctx->num_rows;

        size_t n_frags = 0;
        for (int64_t r = r_start; r < r_end; ++r) {
            int64_t len = pack_get_off(ctx, 0, r + 1) - pack_get_off(ctx, 0, r);
            if (len <= 0) continue;
            if (!ctx->split_overflow) {
                int32_t flen = (int32_t)(len > S ? S : len);
                if (n_frags >= frag_cap) {
                    frag_cap *= 2;
                    frags = (Frag *)realloc(frags, frag_cap * sizeof(Frag));
                    order = (int32_t *)realloc(order, frag_cap * sizeof(int32_t));
                    bin_next = (int32_t *)realloc(bin_next, frag_cap * sizeof(int32_t));
                    bin_len = (int32_t *)realloc(bin_len, frag_cap * sizeof(int32_t));
                    bin_cnt = (int32_t *)realloc(bin_cnt, frag_cap * sizeof(int32_t));
                    bin_fhead = (int32_t *)realloc(bin_fhead, frag_cap * sizeof(int32_t));
                    bin_ftail = (int32_t *)realloc(bin_ftail, frag_cap * sizeof(int32_t));
                    frag_next = (int32_t *)realloc(frag_next, frag_cap * sizeof(int32_t));
                    touched_sp = (int32_t *)realloc(touched_sp, frag_cap * sizeof(int32_t));
                }
                frags[n_frags++] = (Frag){r, 0, flen};
                ++len_count[flen];
            } else {
                for (int64_t off = 0; off < len; off += S) {
                    int32_t flen = (int32_t)((len - off) > S ? S : (len - off));
                    if (n_frags >= frag_cap) {
                        frag_cap *= 2;
                        frags = (Frag *)realloc(frags, frag_cap * sizeof(Frag));
                        order = (int32_t *)realloc(order, frag_cap * sizeof(int32_t));
                        bin_next = (int32_t *)realloc(bin_next, frag_cap * sizeof(int32_t));
                        bin_len = (int32_t *)realloc(bin_len, frag_cap * sizeof(int32_t));
                        bin_cnt = (int32_t *)realloc(bin_cnt, frag_cap * sizeof(int32_t));
                        bin_fhead = (int32_t *)realloc(bin_fhead, frag_cap * sizeof(int32_t));
                        bin_ftail = (int32_t *)realloc(bin_ftail, frag_cap * sizeof(int32_t));
                        frag_next = (int32_t *)realloc(frag_next, frag_cap * sizeof(int32_t));
                        touched_sp = (int32_t *)realloc(touched_sp, frag_cap * sizeof(int32_t));
                    }
                    frags[n_frags++] = (Frag){r, (int32_t)off, flen};
                    ++len_count[flen];
                }
            }
        }
        if (n_frags == 0) continue;

        /* O(N) stable descending counting sort matching Arrow's stable sort(descending, by=length). */
        int32_t cursor = 0;
        for (int32_t L = S; L >= 1; --L) {
            len_pos[L] = cursor;
            cursor += len_count[L];
            len_count[L] = 0;
        }
        for (size_t i = 0; i < n_frags; ++i) {
            order[len_pos[frags[i].len]++] = (int32_t)i;
        }

        int32_t nb = 0;
        size_t n_touched = 0;
        seg_add(tree, seg_n, S);

        for (size_t k = 0; k < n_frags; ++k) {
            int32_t fidx = order[k];
            int32_t flen = frags[fidx].len;
            int32_t space = seg_search(tree, seg_n, flen);
            int32_t b_id;
            if (space < S) {
                b_id = sp_head[space];
                sp_head[space] = bin_next[b_id];
                if (sp_head[space] < 0) {
                    sp_tail[space] = -1;
                    seg_remove(tree, seg_n, space);
                }
            } else {
                b_id = nb++;
                bin_len[b_id] = 0;
                bin_cnt[b_id] = 0;
                bin_fhead[b_id] = -1;
                bin_ftail[b_id] = -1;
            }
            frag_next[fidx] = -1;
            if (bin_fhead[b_id] < 0) bin_fhead[b_id] = bin_ftail[b_id] = fidx;
            else { frag_next[bin_ftail[b_id]] = fidx; bin_ftail[b_id] = fidx; }
            bin_len[b_id] += flen;
            bin_cnt[b_id] += 1;

            int32_t rem = space - flen;
            if (rem > 0) {
                bin_next[b_id] = -1;
                if (sp_head[rem] < 0) {
                    touched_sp[n_touched++] = rem;
                    seg_add(tree, seg_n, rem);
                    sp_head[rem] = sp_tail[rem] = b_id;
                } else {
                    bin_next[sp_tail[rem]] = b_id;
                    sp_tail[rem] = b_id;
                }
            }
        }
        for (size_t t = 0; t < n_touched; ++t) {
            int32_t sp = touched_sp[t];
            if (sp_head[sp] >= 0) {
                sp_head[sp] = sp_tail[sp] = -1;
                seg_remove(tree, seg_n, sp);
            }
        }

        PackedBatch *out = &ctx->res->batches[bid];
        out->num_rows = (size_t)nb;
        out->row_lengths = (int32_t *)malloc((size_t)nb * sizeof(int32_t));
        out->sl_counts = (int32_t *)malloc((size_t)nb * sizeof(int32_t));
        out->sl_vals = (int32_t *)malloc(n_frags * sizeof(int32_t));
        out->total_sl = n_frags;
        int64_t batch_toks = 0;
        size_t sl_w = 0;
        for (int32_t b = 0; b < nb; ++b) {
            out->row_lengths[b] = bin_len[b];
            out->sl_counts[b] = bin_cnt[b];
            batch_toks += bin_len[b];
            for (int32_t fidx = bin_fhead[b]; fidx >= 0; fidx = frag_next[fidx]) {
                out->sl_vals[sl_w++] = frags[fidx].len;
            }
        }
        out->col_bytes = (uint8_t **)calloc((size_t)ctx->num_cols, sizeof(uint8_t *));
        out->col_byte_lens = (size_t *)calloc((size_t)ctx->num_cols, sizeof(size_t));
        for (int32_t c = 0; c < ctx->num_cols; ++c) {
            int32_t es = ctx->col_elem_sizes[c];
            size_t total_b = (size_t)batch_toks * (size_t)es;
            uint8_t *dst = (uint8_t *)malloc(total_b ? total_b : 1);
            out->col_bytes[c] = dst;
            out->col_byte_lens[c] = total_b;
            const uint8_t *src_base = (const uint8_t *)ctx->col_values[c];
            uint8_t *wp = dst;
            for (int32_t b = 0; b < nb; ++b) {
                for (int32_t fidx = bin_fhead[b]; fidx >= 0; fidx = frag_next[fidx]) {
                    const Frag *f = &frags[fidx];
                    int64_t elem_start = pack_get_off(ctx, c, f->row) + f->offset_in_row;
                    size_t nbytes = (size_t)f->len * (size_t)es;
                    memcpy(wp, src_base + elem_start * es, nbytes);
                    wp += nbytes;
                }
            }
        }
    }

    free(tree); free(len_count); free(len_pos); free(sp_head); free(sp_tail);
    free(frags); free(order); free(bin_next); free(bin_len); free(bin_cnt);
    free(bin_fhead); free(bin_ftail); free(frag_next); free(touched_sp);
}

void *pack_bfd_arrow(
    int64_t num_rows,
    int32_t seq_length,
    int32_t batch_size,
    int32_t split_overflow,
    int32_t num_cols,
    const void *const *col_offsets,
    const int32_t *col_offsets_is_i64,
    const int64_t *col_array_offsets,
    const void *const *col_values,
    const int32_t *col_elem_sizes,
    int32_t num_threads
) {
    PackedRunResult *res = (PackedRunResult *)calloc(1, sizeof(PackedRunResult));
    res->num_cols = num_cols;
    res->elem_sizes = (int32_t *)malloc((size_t)num_cols * sizeof(int32_t));
    memcpy(res->elem_sizes, col_elem_sizes, (size_t)num_cols * sizeof(int32_t));
    if (num_rows <= 0 || seq_length <= 0 || batch_size <= 0) return res;

    int64_t num_batches = (num_rows + batch_size - 1) / batch_size;
    res->num_batches = (size_t)num_batches;
    res->batches = (PackedBatch *)calloc((size_t)num_batches, sizeof(PackedBatch));
    int32_t nt = num_threads < 1 ? 1 : (num_threads > num_batches ? (int32_t)num_batches : num_threads);

    PackCtx ctx = {
        num_rows, seq_length, batch_size, split_overflow, num_cols,
        col_offsets, col_offsets_is_i64, col_array_offsets, col_values, col_elem_sizes, res, 0
    };
    atomic_init(&ctx.next_batch, 0);
    run_parallel(nt, pack_worker, &ctx);

    for (size_t b = 0; b < res->num_batches; ++b) {
        res->num_rows += (int64_t)res->batches[b].num_rows;
        res->total_seq_lengths += (int64_t)res->batches[b].total_sl;
        for (size_t i = 0; i < res->batches[b].num_rows; ++i) res->total_tokens += res->batches[b].row_lengths[i];
    }
    return res;
}

int64_t pack_result_num_rows(void *r) { return ((PackedRunResult *)r)->num_rows; }
int64_t pack_result_total_tokens(void *r) { return ((PackedRunResult *)r)->total_tokens; }
int64_t pack_result_total_seq_lengths(void *r) { return ((PackedRunResult *)r)->total_seq_lengths; }

typedef struct {
    const PackedRunResult *res;
    const int64_t *batch_tok_off;
    const int64_t *batch_sl_off;
    int32_t *out_sl_vals;
    void **out_col_bufs;
    int32_t nthreads;
} PackMatCtx;

static void pack_mat_worker(int32_t tid, void *arg) {
    PackMatCtx *ctx = (PackMatCtx *)arg;
    for (size_t b = (size_t)tid; b < ctx->res->num_batches; b += (size_t)ctx->nthreads) {
        const PackedBatch *batch = &ctx->res->batches[b];
        if (batch->total_sl > 0) {
            memcpy(ctx->out_sl_vals + ctx->batch_sl_off[b], batch->sl_vals, batch->total_sl * sizeof(int32_t));
        }
        for (int32_t c = 0; c < ctx->res->num_cols; ++c) {
            if (batch->col_byte_lens && batch->col_byte_lens[c] > 0) {
                int32_t es = ctx->res->elem_sizes[c];
                memcpy(
                    (uint8_t *)ctx->out_col_bufs[c] + ctx->batch_tok_off[b] * es,
                    batch->col_bytes[c],
                    batch->col_byte_lens[c]
                );
            }
        }
    }
}

void pack_result_materialize(
    void *r_ptr,
    int64_t *out_val_offsets,
    int32_t *out_sl_offsets,
    int32_t *out_sl_vals,
    void **out_col_bufs,
    int32_t num_threads
) {
    const PackedRunResult *res = (const PackedRunResult *)r_ptr;
    size_t nb = res->num_batches;
    int64_t *batch_tok_off = (int64_t *)calloc(nb + 1, sizeof(int64_t));
    int64_t *batch_sl_off = (int64_t *)calloc(nb + 1, sizeof(int64_t));
    int64_t row_idx = 0, tok_cur = 0;
    int32_t sl_cur = 0;
    out_val_offsets[0] = 0;
    out_sl_offsets[0] = 0;
    for (size_t b = 0; b < nb; ++b) {
        batch_tok_off[b] = tok_cur;
        batch_sl_off[b] = sl_cur;
        const PackedBatch *batch = &res->batches[b];
        for (size_t i = 0; i < batch->num_rows; ++i) {
            tok_cur += batch->row_lengths[i];
            sl_cur += batch->sl_counts[i];
            ++row_idx;
            out_val_offsets[row_idx] = tok_cur;
            out_sl_offsets[row_idx] = sl_cur;
        }
    }
    batch_tok_off[nb] = tok_cur;
    batch_sl_off[nb] = sl_cur;

    int32_t nt = num_threads < 1 ? 1 : (num_threads > (int32_t)nb ? (int32_t)nb : num_threads);
    if (res->total_tokens < 100000) nt = 1;
    PackMatCtx ctx = {res, batch_tok_off, batch_sl_off, out_sl_vals, out_col_bufs, nt};
    run_parallel(nt, pack_mat_worker, &ctx);
    free(batch_tok_off);
    free(batch_sl_off);
}

void pack_result_destroy(void *r_ptr) {
    if (!r_ptr) return;
    PackedRunResult *res = (PackedRunResult *)r_ptr;
    for (size_t b = 0; b < res->num_batches; ++b) {
        PackedBatch *batch = &res->batches[b];
        free(batch->row_lengths);
        free(batch->sl_counts);
        free(batch->sl_vals);
        if (batch->col_bytes) {
            for (int32_t c = 0; c < res->num_cols; ++c) free(batch->col_bytes[c]);
            free(batch->col_bytes);
        }
        free(batch->col_byte_lens);
    }
    free(res->batches);
    free(res->elem_sizes);
    free(res);
}
