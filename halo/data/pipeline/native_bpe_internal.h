/* Shared internal types, constants, and inline utilities for Halo's native C11 data-prep engine. */
#ifndef HALO_NATIVE_BPE_INTERNAL_H
#define HALO_NATIVE_BPE_INTERNAL_H

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Unicode class nibbles and NFC quick-check bits matching halo/data/pipeline/unicode_tables.py. */
#define C_OTHER 0u
#define C_SPACE 1u
#define C_NUM 2u
#define C_MARK 3u
#define C_LU 4u
#define C_LL 5u
#define C_LT 6u
#define C_LM 7u
#define C_LO 8u
#define FLAG_UNASSIGNED_PY 0x20u
#define FLAG_CCC_NONZERO 0x40u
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

/* Growable buffers. */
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

/* Parallel-for helper (defined in native_bpe_init.c). */
typedef void (*WorkerFn)(int32_t tid, void *ctx);
void run_parallel(int32_t nthreads, WorkerFn fn, void *ctx);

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
    int64_t raw_vocab_count;
    int64_t raw_added_count;
    uint64_t added_fingerprint;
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

/* Canonical-vocab marker (defined in native_bpe_encode.c). */
void bpe_mark_canonical_parallel(BpeModel *m, int32_t num_threads);

/* Pre-tokenizer and fallback scanner (defined in native_bpe_regex.c). */
int bpe_doc_needs_fallback(const BpeModel *m, const uint8_t *s, size_t len, bool check_nfc);
size_t bpe_next_piece_cl100k(const BpeModel *m, const uint8_t *s, size_t len, size_t i);
size_t bpe_next_piece_o200k(const BpeModel *m, const uint8_t *s, size_t len, size_t i);
size_t bpe_next_piece_tekken(const BpeModel *m, const uint8_t *s, size_t len, size_t i);
size_t bpe_next_piece_gpt2(const BpeModel *m, const uint8_t *s, size_t len, size_t i);

#endif /* HALO_NATIVE_BPE_INTERNAL_H */
