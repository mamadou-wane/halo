/* Shared internal types, constants, and inline utilities for Halo's native C11 data-prep engine. */
#ifndef HALO_NATIVE_BPE_INTERNAL_H
#define HALO_NATIVE_BPE_INTERNAL_H

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

#ifndef HALO_COMMON_DEFS
#define HALO_COMMON_DEFS
#if defined(__GNUC__) || defined(__clang__)
#define HALO_EXPORT __attribute__((visibility("default")))
#else
#define HALO_EXPORT
#endif

static inline void hint_hugepage(void *ptr, size_t len) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (ptr && len >= (2u << 20)) {
        uintptr_t p = ((uintptr_t)ptr + 4095u) & ~(uintptr_t)4095u;
        uintptr_t end = (uintptr_t)ptr + len;
        if (end > p) madvise((void *)p, end - p, MADV_HUGEPAGE);
    }
#else
    (void)ptr;
    (void)len;
#endif
}

typedef void (*WorkerFn)(int32_t tid, void *ctx);
void run_parallel(int32_t nthreads, WorkerFn fn, void *ctx);
#endif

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
#define FLAG_DECOMPOSABLE 0x10u
#define FLAG_UNASSIGNED_PY 0x20u
#define FLAG_CCC_NONZERO 0x40u
#define FLAG_NFC_UNSAFE 0x80u

#define REGEX_NONE 0
#define REGEX_CL100K 1
#define REGEX_O200K 2
#define REGEX_TEKKEN 3
#define REGEX_GPT2 4

#define CANONICAL_BIT 0x80000000u
#define CANONICAL_KNOWN_BIT 0x40000000u
#define LEN_MASK 0x3FFFFFFFu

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

static inline bool is_ascii_letter(uint8_t b) { return (uint8_t)((b | 0x20u) - 'a') < 26u; }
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

/* Branchless 1-load LE read for n in [1..8] when at least 8 bytes remain in the document buffer. */
static inline uint64_t load_le_small_safe(const uint8_t *p, size_t n, const uint8_t *buf_end) {
    if (__builtin_expect((size_t)(buf_end - p) >= 8u, 1)) {
        uint64_t raw;
        memcpy(&raw, p, 8);
        return raw & (UINT64_MAX >> (64u - (unsigned)(n << 3)));
    }
    return load_le_small(p, n);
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
    if ((b0 & 0xE0) == 0xC0 && len >= 2 && (s[1] & 0xC0) == 0x80) {
        uint32_t v = (((uint32_t)(b0 & 0x1F)) << 6) | (s[1] & 0x3F);
        if (v >= 0x80) {
            *cp = v;
            return 2;
        }
    } else if ((b0 & 0xF0) == 0xE0 && len >= 3 && (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80) {
        uint32_t v = (((uint32_t)(b0 & 0x0F)) << 12) | (((uint32_t)(s[1] & 0x3F)) << 6) | (s[2] & 0x3F);
        if (v >= 0x800 && !(v >= 0xD800 && v <= 0xDFFF)) {
            *cp = v;
            return 3;
        }
    } else if ((b0 & 0xF8) == 0xF0 && len >= 4 &&
               (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80 && (s[3] & 0xC0) == 0x80) {
        uint32_t v = (((uint32_t)(b0 & 0x07)) << 18) | (((uint32_t)(s[1] & 0x3F)) << 12) |
                     (((uint32_t)(s[2] & 0x3F)) << 6) | (s[3] & 0x3F);
        if (v >= 0x10000 && v < 0x110000) {
            *cp = v;
            return 4;
        }
    }
    *cp = 0xFFFD;
    return 1;
}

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

/* Minimal RFC-8259 JSON cursor (defined in native_bpe_json.c). */
typedef struct {
    const char *s;
    size_t len;
    size_t pos;
} JsonCursor;

static inline void jc_skip_ws(JsonCursor *c) {
    while (c->pos < c->len) {
        unsigned char ch = (unsigned char)c->s[c->pos];
        if (ch <= ' ' && (ch == ' ' || ch == '\n' || ch == '\r' || ch == '\t')) ++c->pos;
        else break;
    }
}

static inline int hex_val(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

bool jc_parse_string(JsonCursor *c, U8Buf *out);
bool jc_parse_int(JsonCursor *c, int64_t *val);
bool jc_parse_bool(JsonCursor *c, bool *val);
bool jc_is_null(JsonCursor *c);
bool jc_skip_value(JsonCursor *c);
bool decode_byte_level(const uint8_t *utf8, size_t len, U8Buf *out);
void ensure_byte_level_inv(void);

/* Flat read-only hash map: byte slice -> token ID (16 bytes/slot, <=60% load). */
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
} HeapScratch;

/* Thread-local L2/L3-resident 1-way direct-mapped caches (1+2-token branchless emit). */
#define FC_BITS 16u
#define FC_SLOTS (1u << FC_BITS)
#define FC_MAX_ID 0x00FFFFFFu

typedef struct {
    uint64_t key8;
    uint32_t len_id0; /* top 8 bits = len (2..8; 0 = empty), low 24 bits = id0 */
    int32_t id1;      /* -1 for 1-token piece, >= 0 for 2-token piece */
} FastPieceSlot;

#define FLC_BITS 15u
#define FLC_SLOTS (1u << FLC_BITS)

typedef struct {
    uint64_t k0;
    uint64_t k1;
    uint32_t len_id0; /* top 8 bits = len (9..16; 0 = empty), low 24 bits = id0 */
    int32_t id1;      /* -1 for 1-token piece, >= 0 for 2-token piece */
} FastLongSlot;

#define WC_SLOTS 16384u
#define WC_MASK (WC_SLOTS - 1u)
#define WC_MAX_KEY 64u
#define WC_MAX_ARENA (2u * 1024u * 1024u)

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

typedef struct {
    uint32_t offset;
    uint32_t len;
    int32_t id;
} AddedLit;

typedef struct {
    uint32_t rank;
    int32_t merged_id;
} SpAsciiPair;

typedef struct {
    VocabMap vocab;
    MergeMap merges;
    int32_t byte_to_id[256];
    int32_t sp_ascii_to_id[128];
    uint8_t sp_break_before_space[128];
    uint8_t sp_can_merge[129][129];
    int32_t sp_isolated_ascii_id[128];
    int32_t sp_punct_space_id[128];
    uint8_t sp_self_only_ascii[128];
    SpAsciiPair *sp_ascii_pairs; /* 128*128 direct L1/L2 initial merge table (NULL for non-SP) */
    bool sp_letter_isolated_ascii;
    bool sp_has_bf_merge;
    uint8_t *uclass;  /* 0x110000 bytes */
    uint32_t *nfc_ccc_slots;
    size_t nfc_ccc_mask;
    uint32_t *nfc_no_slots;
    size_t nfc_no_mask;
    uint64_t *nfc_pair_slots;
    size_t nfc_pair_mask;
    U8Buf added_arena;
    AddedLit *added_lits;
    size_t added_count;
    size_t added_cap;
    int64_t raw_vocab_count;
    int64_t raw_added_count;
    int64_t total_vocab_size;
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

void load_nfc_detail_tables(BpeModel *m, const uint8_t *blob, size_t blob_len);

static inline uint8_t cp_raw(const BpeModel *m, uint32_t cp) {
    return cp < 0x110000 ? m->uclass[cp] : 0;
}
static inline uint8_t cp_class(const BpeModel *m, uint32_t cp) {
    return cp_raw(m, cp) & 0x0Fu;
}

static inline uint8_t nfc_get_ccc(const BpeModel *m, uint32_t cp) {
    size_t pos = ((size_t)(cp * 2654435761u)) & m->nfc_ccc_mask;
    while (m->nfc_ccc_slots[pos] != 0) {
        uint32_t entry = m->nfc_ccc_slots[pos];
        if ((entry >> 8) == cp) return (uint8_t)(entry & 0xFFu);
        pos = (pos + 1u) & m->nfc_ccc_mask;
    }
    return 0;
}

static inline bool nfc_is_no(const BpeModel *m, uint32_t cp) {
    uint32_t want = cp | 0x80000000u;
    size_t pos = ((size_t)(cp * 2654435761u)) & m->nfc_no_mask;
    while (m->nfc_no_slots[pos] != 0) {
        if (m->nfc_no_slots[pos] == want) return true;
        pos = (pos + 1u) & m->nfc_no_mask;
    }
    return false;
}

static inline bool nfc_can_compose(const BpeModel *m, uint32_t a, uint32_t b) {
    uint64_t want = (((uint64_t)a) << 21) | (uint64_t)b | (1ULL << 63);
    size_t pos = (size_t)(hash_u64(want) & m->nfc_pair_mask);
    while (m->nfc_pair_slots[pos] != 0) {
        if (m->nfc_pair_slots[pos] == want) return true;
        pos = (pos + 1u) & m->nfc_pair_mask;
    }
    return false;
}

/* Exact zero-false-negative UAX #15 NFC step check for a single non-ASCII code point. */
static inline bool nfc_step_check(
    const BpeModel *m,
    uint32_t cp,
    uint8_t raw,
    int32_t *last_starter,
    bool *last_decomp,
    uint8_t *last_ccc
) {
    if (__builtin_expect((raw & (FLAG_CCC_NONZERO | FLAG_NFC_UNSAFE)) == 0, 1)) {
        *last_starter = (int32_t)cp;
        *last_decomp = (raw & FLAG_DECOMPOSABLE) != 0;
        *last_ccc = 0;
        return true;
    }
    if (!m->nfc_ccc_slots) {
        bool cur_ccc = (raw & FLAG_CCC_NONZERO) != 0;
        if ((raw & FLAG_NFC_UNSAFE) || (cur_ccc && *last_ccc != 0)) return false;
        *last_ccc = cur_ccc ? 1 : 0;
        return true;
    }
    if ((raw & FLAG_NFC_UNSAFE) && nfc_is_no(m, cp)) return false;
    uint8_t ccc = nfc_get_ccc(m, cp);
    if (ccc != 0) {
        if (*last_decomp) return false;
        if (*last_ccc > ccc) return false;
        if ((raw & FLAG_NFC_UNSAFE) && (*last_ccc == 0 || *last_ccc < ccc) &&
            *last_starter >= 0 && nfc_can_compose(m, (uint32_t)*last_starter, cp)) {
            return false;
        }
        *last_ccc = ccc;
        return true;
    }
    if (*last_ccc == 0 && (raw & FLAG_NFC_UNSAFE) && *last_starter >= 0) {
        uint32_t ls = (uint32_t)*last_starter;
        if (cp >= 0x1161u && cp <= 0x1175u && ls >= 0x1100u && ls <= 0x1112u) return false;
        if (cp >= 0x11A8u && cp <= 0x11C2u && ls >= 0xAC00u && ls <= 0xD7A3u && ((ls - 0xAC00u) % 28u) == 0) {
            return false;
        }
        if (*last_decomp || nfc_can_compose(m, ls, cp)) return false;
    }
    *last_starter = (int32_t)cp;
    *last_decomp = (raw & FLAG_DECOMPOSABLE) != 0;
    *last_ccc = 0;
    return true;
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

static inline int fallback_reason_tail(const BpeModel *m, const uint8_t *s, size_t len, size_t start, bool check_nfc) {
    if (has_added_from(m, s, len, start)) return 1;
    if (check_nfc) {
        size_t i = start;
        while (i < len) {
            if (s[i] < 0x80) { ++i; continue; }
            uint32_t cp = 0;
            i += decode_utf8(s + i, len - i, &cp);
            if (cp_raw(m, cp) & FLAG_UNASSIGNED_PY) return 3;
        }
    }
    return 2;
}

/* Shared encode context between native_bpe_encode.c (setup/cold) and native_bpe_hot.c (hot loop). */
typedef struct {
    int64_t row_start;
    int64_t num_rows;
    const void *offsets_ptr;
    int offsets_is_i64;
    int64_t array_offset;
    const uint8_t *data_ptr;
    const uint8_t *validity_ptr;
} ArrowStrChunk;

typedef struct {
    int32_t slab_id;
    size_t slab_offset;
    size_t num_tokens;
    int64_t start_row;
    size_t num_rows;
    I64Buf fallbacks;
    U8Buf fallback_reasons;
} TokChunk;

typedef struct {
    int64_t num_docs;
    int64_t native_tokens;
    I32Buf *slabs;
    int32_t num_slabs;
    int32_t *all_lengths;
    TokChunk *chunks;
    size_t num_chunks;
    I64Buf fallback_indices;
    U8Buf fallback_reasons;
    I64Buf fb_str_offs;
    U8Buf fb_str_bytes;
} TokenizeRunResult;

typedef struct {
    _Atomic uint64_t key8; /* 0 = empty, 1 = writer-claimed, >= 256 = published (len >= 2, last byte != 0) */
    int32_t id0;
    int32_t id1;
} SpSharedFcSlot;

typedef struct {
    uint64_t k0;
    uint64_t k1;
    int32_t id0;
    int32_t id1;
    int32_t id2;
    _Atomic uint32_t n; /* 0 = empty, 4 = writer-claimed, 1..3 = published */
} SpSharedLongSlot;

typedef struct {
    const BpeModel *m;
    const ArrowStrChunk *in_chunks;
    int32_t num_in_chunks;
    int64_t total_rows;
    const int64_t *row_indices;
    int32_t cap;
    bool add_eos;
    int32_t eos_id;
    bool check_nfc;
    int64_t chunk_size;
    int64_t num_chunks;
    int64_t est_bytes_per_thread;
    I32Buf *slabs;
    int32_t *all_lengths;
    TokChunk *chunks;
    SpSharedFcSlot *sp_sfc;
    SpSharedLongSlot *sp_sflc;
    uint32_t sp_sfc_mask;
    uint32_t sp_sflc_mask;
    _Atomic int64_t next_chunk;
} EncodeCtx;

/* Lazy NFC state for fused single-pass cl100k scanning (cold helpers live in native_bpe_regex.c). */
typedef struct {
    size_t non_ascii_end;
    int32_t last_starter;
    bool last_decomp;
    uint8_t last_ccc;
} LazyNfcState;

/* Internal cross-TU functions (hidden visibility when compiled with -fvisibility=hidden). */
int32_t hot_vocab_find_direct(const BpeModel *m, const uint8_t *data, uint32_t len, uint64_t h);
void bpe_heap_run(const BpeModel *m, HeapScratch *hs);
void encode_doc_general(
    const BpeModel *m, const uint8_t *s, size_t len, WordCache *cache, I32Buf *out, HeapScratch *hs
);
void encode_worker_hot(int32_t tid, void *arg);

int bpe_check_utf8_nfc(
    const BpeModel *m, const uint8_t *s, size_t len, size_t cp_start, size_t cp_end,
    uint32_t cp, uint8_t raw, bool do_nfc, LazyNfcState *st
);
int bpe_consume_letters_checked(
    const BpeModel *m, const uint8_t *s, size_t len, size_t *cur_ptr, bool do_nfc, LazyNfcState *st
);
int bpe_consume_not_s_l_n_checked(
    const BpeModel *m, const uint8_t *s, size_t len, size_t *cur_ptr,
    bool has_sab, uint8_t sab, bool do_nfc, LazyNfcState *st
);
int bpe_check_span_nfc(
    const BpeModel *m, const uint8_t *s, size_t len, size_t start, size_t end, bool do_nfc, LazyNfcState *st
);
int bpe_next_piece_cl100k_nonascii(
    const BpeModel *m, const uint8_t *s, size_t len, size_t i,
    bool has_sab, uint8_t sab, bool do_nfc, LazyNfcState *st, size_t *out_end
);

int bpe_doc_needs_fallback(const BpeModel *m, const uint8_t *s, size_t len, bool check_nfc);
size_t bpe_next_piece_cl100k(const BpeModel *m, const uint8_t *s, size_t len, size_t i);
size_t bpe_next_piece_o200k(const BpeModel *m, const uint8_t *s, size_t len, size_t i);
size_t bpe_next_piece_tekken(const BpeModel *m, const uint8_t *s, size_t len, size_t i);
size_t bpe_next_piece_gpt2(const BpeModel *m, const uint8_t *s, size_t len, size_t i);

/* Split-TU internal helpers (native_bpe_init_maps.c, native_bpe_hot_piece.c). */
#if defined(__GNUC__) || defined(__clang__)
#define HALO_NOINLINE __attribute__((noinline))
#else
#define HALO_NOINLINE
#endif

typedef struct {
    FastPieceSlot *fc;
    FastLongSlot *flc;
    WordCache *wc;
    HeapScratch *hs;
} ThreadCaches;

static inline uint32_t fc_index(uint64_t k, size_t len) {
    return (uint32_t)(((k ^ (k >> 29) ^ ((uint64_t)len << 48)) * 0x9e3779b97f4a7c15ULL) >> (64u - FC_BITS));
}

static inline uint32_t flc_index(uint64_t k0, uint64_t k1, size_t len) {
    uint64_t mix = (k0 ^ (k1 * 0xbf58476d1ce4e5b9ULL) ^ ((uint64_t)len << 48));
    return (uint32_t)(((mix ^ (mix >> 29)) * 0x9e3779b97f4a7c15ULL) >> (64u - FLC_BITS));
}

void vocab_init(VocabMap *v, size_t initial_cap, size_t arena_reserve);
void vocab_free(VocabMap *v);
void vocab_insert(VocabMap *v, const uint8_t *data, uint32_t len, int32_t id);
void merges_init(MergeMap *m, size_t initial_cap);
void merges_free(MergeMap *m);
void merges_insert(MergeMap *m, int32_t a, int32_t b, uint32_t rank, int32_t merged_id);
bool bpe_parse_merges_parallel(
    BpeModel *m, const char *json_str, size_t merges_pos, size_t merges_end, int32_t num_threads
);
uint64_t fnv1a_added(int64_t id, const uint8_t *s, size_t len);
HALO_EXPORT void bpe_destroy(void *handle);

void hot_wc_init(WordCache *c);
void hot_wc_free(WordCache *c);
void hot_hs_init(HeapScratch *hs);
void hot_hs_free(HeapScratch *hs);
HALO_NOINLINE int32_t *hot_emit_byte_level_piece_slow(
    const BpeModel *m,
    const uint8_t *ptr,
    size_t len,
    const uint8_t *doc_end,
    uint64_t k8,
    uint32_t fc_slot,
    ThreadCaches *tc,
    int32_t *op
);
int bpe_encode_doc_cl100k_fused(
    const BpeModel *m,
    const uint8_t *s,
    size_t len,
    bool check_nfc,
    ThreadCaches *tc,
    int32_t *op_start,
    size_t *out_written
);
#define SP_FC_BITS 14u
#define SP_FC_SLOTS (1u << SP_FC_BITS)
#define SP_FLC_BITS 13u
#define SP_FLC_SLOTS (1u << SP_FLC_BITS)
#define SP_SFC_BITS 19u
#define SP_SFC_SLOTS (1u << SP_SFC_BITS)
#define SP_SFLC_BITS 19u
#define SP_SFLC_SLOTS (1u << SP_SFLC_BITS)
#define SP_WC_SLOTS 4096u
#define SP_WC_MASK (SP_WC_SLOTS - 1u)

typedef struct {
    uint64_t key8;
    int32_t id0;
    int32_t id1; /* -1 for 1-token piece, >= 0 for 2-token piece */
} SpFastSlot;

typedef struct {
    uint64_t k0;
    uint64_t k1;
    int32_t id0;
    int32_t id1;
    int32_t id2;
    uint32_t n; /* 1, 2, or 3 */
} SpLongSlot;

typedef struct {
    SpFastSlot *fc;
    SpLongSlot *flc;
    SpSharedFcSlot *sfc;
    SpSharedLongSlot *sflc;
    uint32_t sfc_mask;
    uint32_t sflc_mask;
    WordCache *wc;
    HeapScratch *hs;
} SpThreadCaches;

static inline uint32_t sp_fc_index(uint64_t k) {
    return (uint32_t)(((k ^ (k >> 29)) * 0x9e3779b97f4a7c15ULL) >> (64u - SP_FC_BITS));
}

static inline uint32_t sp_flc_index(uint64_t k0, uint64_t k1) {
    uint64_t mix = k0 ^ (k1 * 0xbf58476d1ce4e5b9ULL);
    return (uint32_t)(((mix ^ (mix >> 29)) * 0x9e3779b97f4a7c15ULL) >> (64u - SP_FLC_BITS));
}

void sp_wc_init(WordCache *c);
HALO_NOINLINE int32_t *hot_emit_sp_fc_miss(
    const BpeModel *m,
    const uint8_t *ptr,
    size_t len,
    uint64_t k8,
    SpFastSlot *slot,
    SpThreadCaches *sc,
    int32_t *op
);
HALO_NOINLINE int32_t *hot_emit_sp_flc_miss(
    const BpeModel *m,
    const uint8_t *ptr,
    size_t len,
    uint64_t k0,
    uint64_t k1,
    SpLongSlot *slot,
    SpThreadCaches *sc,
    int32_t *op
);
HALO_NOINLINE int32_t *hot_emit_sp_long_piece(
    const BpeModel *m, const uint8_t *ptr, size_t len, SpThreadCaches *sc, int32_t *op
);
int bpe_encode_doc_sp_fused(
    const BpeModel *m,
    const uint8_t *s,
    size_t len,
    SpThreadCaches *sc,
    int32_t *op_start,
    size_t *out_written
);
void bpe_init_sp_tables(BpeModel *m);

static inline bool bpe_can_use_sp_fused(const BpeModel *m) {
    return !m->is_byte_level &&
           m->regex_kind == REGEX_NONE &&
           !m->needs_nfc &&
           !m->ignore_merges &&
           m->byte_fallback &&
           !m->sp_has_bf_merge &&
           m->sp_ascii_to_id[' '] >= 0 &&
           m->sp_ascii_pairs != NULL &&
           (m->added_count == 0 ||
            (m->single_added_byte >= 0 && ASCII_CLASS[(uint8_t)m->single_added_byte] == C_OTHER));
}

#endif /* HALO_NATIVE_BPE_INTERNAL_H */
