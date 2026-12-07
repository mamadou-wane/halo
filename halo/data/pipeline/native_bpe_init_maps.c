/* Native C11 BPE model loader and compact hash tables. */
#include "native_bpe_internal.h"

void vocab_init(VocabMap *v, size_t initial_cap, size_t arena_reserve) {
    size_t cap = 1024;
    while (cap < initial_cap) cap <<= 1;
    v->slots = (VocabSlot *)calloc(cap, sizeof(VocabSlot));
    v->cap = cap;
    v->mask = cap - 1;
    v->count = 0;
    memset(&v->arena, 0, sizeof(v->arena));
    u8_reserve(&v->arena, arena_reserve);
}

void vocab_free(VocabMap *v) {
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

void vocab_insert(VocabMap *v, const uint8_t *data, uint32_t len, int32_t id) {
    /* <=60% load keeps 151k-entry vocabs in 262k slots (4 MB instead of 8 MB) for higher L3 residency. */
    if ((v->count + 1) * 5 >= v->cap * 3) vocab_rehash(v);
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

void merges_init(MergeMap *m, size_t initial_cap) {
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

void merges_free(MergeMap *m) {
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

void merges_insert(MergeMap *m, int32_t a, int32_t b, uint32_t rank, int32_t merged_id) {
    /* <=60% load keeps 151k merges in 262k slots (4 MB instead of 8 MB). */
    if ((m->count + 1) * 5 >= m->cap * 3) merges_rehash(m);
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

static inline bool buf_eq_lit(const U8Buf *b, const char *lit) {
    size_t n = strlen(lit);
    return b->len == n && (n == 0 || memcmp(b->data, lit, n) == 0);
}

uint64_t fnv1a_added(int64_t id, const uint8_t *s, size_t len) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)id;
    h *= 1099511628211ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

HALO_EXPORT int64_t bpe_model_vocab_count(void *handle) { return ((const BpeModel *)handle)->raw_vocab_count; }
HALO_EXPORT int64_t bpe_model_added_count(void *handle) { return ((const BpeModel *)handle)->raw_added_count; }
HALO_EXPORT int64_t bpe_model_total_vocab_size(void *handle) { return ((const BpeModel *)handle)->total_vocab_size; }
HALO_EXPORT uint64_t bpe_model_added_fingerprint(void *handle) { return ((const BpeModel *)handle)->added_fingerprint; }

HALO_EXPORT int32_t bpe_model_token_to_id(void *handle, const char *tok, int32_t tok_len) {
    if (!handle || !tok || tok_len < 0) return -1;
    const BpeModel *m = (const BpeModel *)handle;
    uint32_t len = (uint32_t)tok_len;
    for (size_t i = 0; i < m->added_count; ++i) {
        if (m->added_lits[i].len == len &&
            (len == 0 || memcmp(m->added_arena.data + m->added_lits[i].offset, tok, len) == 0)) {
            return m->added_lits[i].id;
        }
    }
    if (m->is_byte_level) {
        U8Buf dec = {0};
        int32_t id = -1;
        if (decode_byte_level((const uint8_t *)tok, len, &dec)) {
            id = vocab_find(&m->vocab, dec.data, (uint32_t)dec.len, hash_bytes(dec.data, dec.len));
        }
        u8_free(&dec);
        return id;
    }
    return vocab_find(&m->vocab, (const uint8_t *)tok, len, hash_bytes((const uint8_t *)tok, len));
}

HALO_EXPORT void bpe_destroy(void *handle) {
    if (!handle) return;
    BpeModel *m = (BpeModel *)handle;
    vocab_free(&m->vocab);
    merges_free(&m->merges);
    free(m->uclass);
    free(m->nfc_ccc_slots);
    free(m->nfc_no_slots);
    free(m->nfc_pair_slots);
    u8_free(&m->added_arena);
    free(m->added_lits);
    free(m);
}

