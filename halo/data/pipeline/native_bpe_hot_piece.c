/* Hot BPE piece caches & slow merge path (-O1). */
#include "native_bpe_internal.h"

void hot_wc_init(WordCache *c) {
    c->slots = (WordCacheEntry *)calloc(WC_SLOTS, sizeof(WordCacheEntry));
    memset(&c->key_arena, 0, sizeof(c->key_arena));
    memset(&c->val_arena, 0, sizeof(c->val_arena));
    u8_reserve(&c->key_arena, 64 * 1024);
    i32_reserve(&c->val_arena, 16 * 1024);
}

void hot_wc_free(WordCache *c) {
    free(c->slots);
    u8_free(&c->key_arena);
    i32_free(&c->val_arena);
}

static inline bool wc_lookup_raw(
    const WordCache *c, const uint8_t *ptr, uint32_t len, uint64_t h, int32_t **op_ptr
) {
    const WordCacheEntry *e = &c->slots[h & WC_MASK];
    if (e->hash != h || e->key_len != len) return false;
    if (len <= 8) {
        if (e->key_data != load_le_small(ptr, len)) return false;
    } else {
        if (!bytes_eq(c->key_arena.data + e->key_data, ptr, len)) return false;
    }
    int32_t *op = *op_ptr;
    if (e->val_len == 1) {
        *op++ = e->val_data;
    } else {
        memcpy(op, c->val_arena.data + e->val_data, (size_t)e->val_len * sizeof(int32_t));
        op += e->val_len;
    }
    *op_ptr = op;
    return true;
}

static inline void wc_store(
    WordCache *c, const uint8_t *ptr, uint32_t len, uint64_t h, const int32_t *ids, size_t n
) {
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

static inline void set_pair_rank(const BpeModel *m, const int32_t *syms, uint32_t *prank, int32_t *pmerged, size_t k) {
    uint32_t rk;
    int32_t mg;
    if (merges_find(&m->merges, syms[k], syms[k + 1], &rk, &mg)) {
        prank[k] = rk;
        pmerged[k] = mg;
    } else {
        prank[k] = UINT32_MAX;
    }
}

/* Incremental BPE merge on short symbol arrays (len <= 64), one merge at a time at the lowest (rank, pos) like HF's
   Word::merge_all. Merging every occurrence of the best pair at once differs when a merge creates a lower-ranked
   pair, which tiktoken-converted merge lists allow (Inkling-2: " >>>>>"). */
static void bpe_short_hot(const BpeModel *m, int32_t *syms, size_t *n_ptr) {
    size_t n = *n_ptr;
    if (n < 2) return;
    uint32_t prank[64];
    int32_t pmerged[64];
    for (size_t i = 0; i + 1 < n; ++i) set_pair_rank(m, syms, prank, pmerged, i);
    while (n >= 2) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < n; ++i) {
            if (prank[i] < best_rank) {
                best_rank = prank[i];
                best_i = i;
            }
        }
        if (best_rank == UINT32_MAX) break;
        syms[best_i] = pmerged[best_i];
        --n;
        for (size_t i = best_i + 1; i < n; ++i) syms[i] = syms[i + 1];
        for (size_t i = best_i + 1; i + 1 < n; ++i) {
            prank[i] = prank[i + 1];
            pmerged[i] = pmerged[i + 1];
        }
        if (best_i > 0) set_pair_rank(m, syms, prank, pmerged, best_i - 1);
        if (best_i + 1 < n) set_pair_rank(m, syms, prank, pmerged, best_i);
    }
    *n_ptr = n;
}

/* Lazy thread-safe canonical check: verifies vocab slot canonicality on first hit via relaxed atomic bitmask. */
int32_t hot_vocab_find_direct(const BpeModel *m, const uint8_t *data, uint32_t len, uint64_t h) {
    const VocabMap *v = &m->vocab;
    uint32_t t = tag32(h);
    size_t pos = h & v->mask;
    while (v->slots[pos].hash32 != 0) {
        if (v->slots[pos].hash32 == t) {
            uint32_t lf = __atomic_load_n(&v->slots[pos].len_flags, __ATOMIC_RELAXED);
            if ((lf & LEN_MASK) == len && bytes_eq(v->arena.data + v->slots[pos].offset, data, len)) {
                if (__builtin_expect((lf & CANONICAL_KNOWN_BIT) != 0, 1)) {
                    return (lf & CANONICAL_BIT) ? v->slots[pos].id : -1;
                }
                bool is_can = false;
                if (len == 1) {
                    is_can = (m->byte_to_id[data[0]] == v->slots[pos].id);
                } else if (len <= 64) {
                    int32_t syms[64];
                    size_t n = len;
                    for (size_t i = 0; i < len; ++i) syms[i] = m->byte_to_id[data[i]];
                    bpe_short_hot(m, syms, &n);
                    is_can = (n == 1 && syms[0] == v->slots[pos].id);
                } else {
                    return -1;
                }
                uint32_t bits = CANONICAL_KNOWN_BIT | (is_can ? CANONICAL_BIT : 0u);
                __atomic_fetch_or(&((VocabSlot *)v->slots)[pos].len_flags, bits, __ATOMIC_RELAXED);
                return is_can ? v->slots[pos].id : -1;
            }
        }
        pos = (pos + 1) & v->mask;
    }
    return -1;
}

void hot_hs_init(HeapScratch *hs) {
    memset(hs, 0, sizeof(*hs));
    i32_reserve(&hs->syms, 512);
}

void hot_hs_free(HeapScratch *hs) {
    i32_free(&hs->syms);
    i32_free(&hs->prev);
    i32_free(&hs->next);
    u8_free(&hs->alive);
    free(hs->heap);
}

HALO_NOINLINE int32_t *hot_emit_byte_level_piece_slow(
    const BpeModel *m,
    const uint8_t *ptr,
    size_t len,
    const uint8_t *doc_end,
    uint64_t k8,
    uint32_t fc_slot,
    ThreadCaches *tc,
    int32_t *op
) {
    if (len <= 8) {
        uint64_t h8 = hash_u64(k8 ^ ((uint64_t)len * 0x9e3779b97f4a7c15ULL));
        h8 = h8 ? h8 : 1ULL;
        FastPieceSlot *fs = &tc->fc[fc_slot];
        int32_t direct = hot_vocab_find_direct(m, ptr, (uint32_t)len, h8);
        if (__builtin_expect(direct >= 0, 1)) {
            if ((uint32_t)direct <= FC_MAX_ID) {
                fs->key8 = k8;
                fs->len_id0 = ((uint32_t)len << 24) | (uint32_t)direct;
                fs->id1 = -1;
            }
            *op++ = direct;
            return op;
        }
        if (wc_lookup_raw(tc->wc, ptr, (uint32_t)len, h8, &op)) return op;
        int32_t syms[8];
        size_t n = len;
        for (size_t i = 0; i < len; ++i) syms[i] = m->byte_to_id[ptr[i]];
        bpe_short_hot(m, syms, &n);
        if (n == 1) {
            if ((uint32_t)syms[0] <= FC_MAX_ID) {
                fs->key8 = k8;
                fs->len_id0 = ((uint32_t)len << 24) | (uint32_t)syms[0];
                fs->id1 = -1;
            }
            *op++ = syms[0];
        } else if (n == 2 && (uint32_t)syms[0] <= FC_MAX_ID && syms[1] >= 0) {
            fs->key8 = k8;
            fs->len_id0 = ((uint32_t)len << 24) | (uint32_t)syms[0];
            fs->id1 = syms[1];
            *op++ = syms[0];
            *op++ = syms[1];
        } else {
            wc_store(tc->wc, ptr, (uint32_t)len, h8, syms, n);
            memcpy(op, syms, n * sizeof(int32_t));
            op += n;
        }
        return op;
    }

    if (len <= 16) {
        uint64_t k0;
        memcpy(&k0, ptr, 8);
        uint64_t k1 = load_le_small_safe(ptr + 8, len - 8, doc_end);
        FastLongSlot *fl = &tc->flc[flc_index(k0, k1, len)];
        if (__builtin_expect(fl->k0 == k0 && fl->k1 == k1 && (fl->len_id0 >> 24) == (uint32_t)len, 1)) {
            op[0] = (int32_t)(fl->len_id0 & FC_MAX_ID);
            op[1] = fl->id1;
            return op + 1 + (fl->id1 >= 0);
        }
        uint64_t h = hash_bytes(ptr, len);
        int32_t direct = hot_vocab_find_direct(m, ptr, (uint32_t)len, h);
        if (direct >= 0) {
            if ((uint32_t)direct <= FC_MAX_ID) {
                fl->k0 = k0;
                fl->k1 = k1;
                fl->len_id0 = ((uint32_t)len << 24) | (uint32_t)direct;
                fl->id1 = -1;
            }
            *op++ = direct;
            return op;
        }
        if (wc_lookup_raw(tc->wc, ptr, (uint32_t)len, h, &op)) return op;
        int32_t syms[16];
        size_t n = len;
        for (size_t i = 0; i < len; ++i) syms[i] = m->byte_to_id[ptr[i]];
        bpe_short_hot(m, syms, &n);
        if (n == 1) {
            if ((uint32_t)syms[0] <= FC_MAX_ID) {
                fl->k0 = k0;
                fl->k1 = k1;
                fl->len_id0 = ((uint32_t)len << 24) | (uint32_t)syms[0];
                fl->id1 = -1;
            }
            *op++ = syms[0];
        } else if (n == 2 && (uint32_t)syms[0] <= FC_MAX_ID && syms[1] >= 0) {
            fl->k0 = k0;
            fl->k1 = k1;
            fl->len_id0 = ((uint32_t)len << 24) | (uint32_t)syms[0];
            fl->id1 = syms[1];
            *op++ = syms[0];
            *op++ = syms[1];
        } else {
            wc_store(tc->wc, ptr, (uint32_t)len, h, syms, n);
            memcpy(op, syms, n * sizeof(int32_t));
            op += n;
        }
        return op;
    }

    uint64_t h = hash_bytes(ptr, len);
    if (len <= WC_MAX_KEY) {
        if (wc_lookup_raw(tc->wc, ptr, (uint32_t)len, h, &op)) return op;
        int32_t direct = hot_vocab_find_direct(m, ptr, (uint32_t)len, h);
        if (direct >= 0) {
            wc_store(tc->wc, ptr, (uint32_t)len, h, &direct, 1);
            *op++ = direct;
            return op;
        }
        int32_t syms[64];
        size_t n = len;
        for (size_t i = 0; i < len; ++i) syms[i] = m->byte_to_id[ptr[i]];
        bpe_short_hot(m, syms, &n);
        wc_store(tc->wc, ptr, (uint32_t)len, h, syms, n);
        memcpy(op, syms, n * sizeof(int32_t));
        op += n;
        return op;
    }

    int32_t direct = hot_vocab_find_direct(m, ptr, (uint32_t)len, h);
    if (direct >= 0) {
        *op++ = direct;
        return op;
    }
    i32_reserve(&tc->hs->syms, len);
    tc->hs->syms.len = len;
    for (size_t i = 0; i < len; ++i) tc->hs->syms.data[i] = m->byte_to_id[ptr[i]];
    bpe_heap_run(m, tc->hs);
    memcpy(op, tc->hs->syms.data, tc->hs->syms.len * sizeof(int32_t));
    op += tc->hs->syms.len;
    return op;
}

