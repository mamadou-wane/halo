/* Hot SentencePiece 2-level piece caches (L1 per-thread + L2 shared lock-free 4-way) & BPE slow path (-O1). */
#include "native_bpe_internal.h"

void sp_wc_init(WordCache *c) {
    c->slots = (WordCacheEntry *)calloc(SP_WC_SLOTS, sizeof(WordCacheEntry));
    memset(&c->key_arena, 0, sizeof(c->key_arena));
    memset(&c->val_arena, 0, sizeof(c->val_arena));
    u8_reserve(&c->key_arena, 16 * 1024);
    i32_reserve(&c->val_arena, 4 * 1024);
}

static inline bool sp_wc_lookup_raw(
    const WordCache *c, const uint8_t *ptr, uint32_t len, uint64_t h, int32_t **op_ptr
) {
    const WordCacheEntry *e = &c->slots[h & SP_WC_MASK];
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

static inline void sp_wc_store(
    WordCache *c, const uint8_t *ptr, uint32_t len, uint64_t h, const int32_t *ids, size_t n
) {
    if (len > WC_MAX_KEY || n == 0 || n > 65535) return;
    if (c->key_arena.len + len > WC_MAX_ARENA || c->val_arena.len + n > WC_MAX_ARENA / sizeof(int32_t)) {
        memset(c->slots, 0, SP_WC_SLOTS * sizeof(WordCacheEntry));
        c->key_arena.len = 0;
        c->val_arena.len = 0;
    }
    WordCacheEntry *e = &c->slots[h & SP_WC_MASK];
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

static inline void sp_set_pair(
    const BpeModel *m, const int32_t *syms, uint32_t *prank, int32_t *pmerged, size_t k
) {
    uint32_t rk;
    int32_t mg;
    if (merges_find(&m->merges, syms[k], syms[k + 1], &rk, &mg)) {
        prank[k] = rk;
        pmerged[k] = mg;
    } else {
        prank[k] = UINT32_MAX;
    }
}

/* Incremental BPE merge loop given pre-filled initial prank/pmerged (matching HF Word::merge_all). */
static inline void bpe_short_sp_loop(
    const BpeModel *m, int32_t *syms, uint32_t *prank, int32_t *pmerged, size_t *n_ptr
) {
    size_t n = *n_ptr;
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
        if (best_i > 0) sp_set_pair(m, syms, prank, pmerged, best_i - 1);
        if (best_i + 1 < n) sp_set_pair(m, syms, prank, pmerged, best_i);
    }
    *n_ptr = n;
}

/* Fast ASCII BPE merge (zero DRAM probes for initial pairs via L1/L2 m->sp_ascii_pairs[128][128]). */
static inline size_t bpe_short_sp_ascii(
    const BpeModel *m, const uint8_t *s, size_t len, int32_t *syms
) {
    const int32_t *a2id = m->sp_ascii_to_id;
    const int32_t *b2id = m->byte_to_id;
    const SpAsciiPair *pairs = m->sp_ascii_pairs;
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = s[i];
        int32_t id = a2id[b];
        syms[i] = (id >= 0) ? id : b2id[b];
    }
    if (len < 2) return len;
    uint32_t prank[64];
    int32_t pmerged[64];
    for (size_t i = 0; i + 1 < len; ++i) {
        SpAsciiPair ap = pairs[((size_t)s[i] << 7) | s[i + 1]];
        prank[i] = ap.rank;
        pmerged[i] = ap.merged_id;
    }
    size_t n = len;
    bpe_short_sp_loop(m, syms, prank, pmerged, &n);
    return n;
}

/* General UTF-8 BPE merge (len <= 64, handles non-ASCII + byte fallback). */
static size_t bpe_short_sp_utf8(const BpeModel *m, const uint8_t *s, size_t len, int32_t *syms) {
    size_t n = 0;
    size_t i = 0;
    while (i < len) {
        uint8_t b = s[i];
        if (__builtin_expect(b < 0x80, 1)) {
            int32_t id = m->sp_ascii_to_id[b];
            syms[n++] = (id >= 0) ? id : m->byte_to_id[b];
            ++i;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(s + i, len - i, &cp);
            int32_t id = vocab_find(&m->vocab, s + i, (uint32_t)step, hash_bytes(s + i, step));
            if (id >= 0) {
                syms[n++] = id;
            } else {
                for (size_t k = 0; k < step; ++k) syms[n++] = m->byte_to_id[s[i + k]];
            }
            i += step;
        }
    }
    if (n < 2) return n;
    uint32_t prank[64];
    int32_t pmerged[64];
    for (size_t k = 0; k + 1 < n; ++k) sp_set_pair(m, syms, prank, pmerged, k);
    bpe_short_sp_loop(m, syms, prank, pmerged, &n);
    return n;
}

static inline size_t sp_normalize_short(const uint8_t *ptr, size_t len, uint8_t norm[48]) {
    size_t w = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = ptr[i];
        if (b == ' ') {
            norm[w++] = 0xE2;
            norm[w++] = 0x96;
            norm[w++] = 0x81;
        } else {
            norm[w++] = b;
        }
    }
    return w;
}

/* Thread-safe lazy canonical direct vocab lookup for SentencePiece normalized strings. */
static int32_t hot_vocab_find_direct_sp(
    const BpeModel *m,
    const uint8_t *norm,
    uint32_t norm_len,
    const uint8_t *raw_ptr,
    size_t raw_len,
    bool all_ascii
) {
    const VocabMap *v = &m->vocab;
    uint64_t h = hash_bytes(norm, norm_len);
    uint32_t t = tag32(h);
    size_t pos = h & v->mask;
    while (v->slots[pos].hash32 != 0) {
        if (v->slots[pos].hash32 == t) {
            uint32_t lf = __atomic_load_n(&v->slots[pos].len_flags, __ATOMIC_RELAXED);
            if ((lf & LEN_MASK) == norm_len && bytes_eq(v->arena.data + v->slots[pos].offset, norm, norm_len)) {
                if (__builtin_expect((lf & CANONICAL_KNOWN_BIT) != 0, 1)) {
                    return (lf & CANONICAL_BIT) ? v->slots[pos].id : -1;
                }
                int32_t syms[64];
                size_t n = all_ascii
                    ? bpe_short_sp_ascii(m, raw_ptr, raw_len, syms)
                    : bpe_short_sp_utf8(m, raw_ptr, raw_len, syms);
                bool is_can = (n == 1 && syms[0] == v->slots[pos].id);
                uint32_t bits = CANONICAL_KNOWN_BIT | (is_can ? CANONICAL_BIT : 0u);
                __atomic_fetch_or(&((VocabSlot *)v->slots)[pos].len_flags, bits, __ATOMIC_RELAXED);
                return is_can ? v->slots[pos].id : -1;
            }
        }
        pos = (pos + 1) & v->mask;
    }
    return -1;
}

/* Write-once lock-free publish into 4-way shared L3 short-piece bucket (one 64B cache line). */
static inline void sp_sfc_publish(SpSharedFcSlot *sfc, uint32_t bucket, uint64_t k8, int32_t id0, int32_t id1) {
    for (uint32_t p = 0; p < 4u; ++p) {
        uint64_t sk = atomic_load_explicit(&sfc[bucket + p].key8, memory_order_relaxed);
        if (sk == k8) return;
        if (sk == 0) {
            uint64_t zero = 0;
            if (atomic_compare_exchange_strong_explicit(
                    &sfc[bucket + p].key8, &zero, 1ULL, memory_order_acq_rel, memory_order_relaxed)) {
                sfc[bucket + p].id0 = id0;
                sfc[bucket + p].id1 = id1;
                atomic_store_explicit(&sfc[bucket + p].key8, k8, memory_order_release);
                return;
            }
        }
    }
}

/* Write-once lock-free publish into 4-way shared L3 long-piece bucket. */
static inline void sp_sflc_publish(
    SpSharedLongSlot *sflc, uint32_t bucket, uint64_t k0, uint64_t k1, int32_t id0, int32_t id1, int32_t id2, uint32_t cnt
) {
    for (uint32_t p = 0; p < 4u; ++p) {
        uint32_t sn = atomic_load_explicit(&sflc[bucket + p].n, memory_order_acquire);
        if (sn >= 1u && sn <= 3u && sflc[bucket + p].k0 == k0 && sflc[bucket + p].k1 == k1) return;
        if (sn == 0) {
            uint32_t zero = 0;
            if (atomic_compare_exchange_strong_explicit(
                    &sflc[bucket + p].n, &zero, 4u, memory_order_acq_rel, memory_order_relaxed)) {
                sflc[bucket + p].k0 = k0;
                sflc[bucket + p].k1 = k1;
                sflc[bucket + p].id0 = id0;
                sflc[bucket + p].id1 = id1;
                sflc[bucket + p].id2 = id2;
                atomic_store_explicit(&sflc[bucket + p].n, cnt, memory_order_release);
                return;
            }
        }
    }
}

HALO_NOINLINE int32_t *hot_emit_sp_fc_miss(
    const BpeModel *m,
    const uint8_t *ptr,
    size_t len,
    uint64_t k8,
    SpFastSlot *slot,
    SpThreadCaches *sc,
    int32_t *op
) {
    bool all_ascii = (k8 & 0x8080808080808080ULL) == 0;
    /* Exact 2-byte ASCII fast path: zero shared/wc/vocab/merges DRAM probes! */
    if (len == 2 && all_ascii) {
        SpAsciiPair ap = m->sp_ascii_pairs[((size_t)ptr[0] << 7) | ptr[1]];
        if (ap.rank != UINT32_MAX) {
            slot->key8 = k8;
            slot->id0 = ap.merged_id;
            slot->id1 = -1;
            *op++ = ap.merged_id;
            return op;
        }
        int32_t i0 = (m->sp_ascii_to_id[ptr[0]] >= 0) ? m->sp_ascii_to_id[ptr[0]] : m->byte_to_id[ptr[0]];
        int32_t i1 = (m->sp_ascii_to_id[ptr[1]] >= 0) ? m->sp_ascii_to_id[ptr[1]] : m->byte_to_id[ptr[1]];
        slot->key8 = k8;
        slot->id0 = i0;
        slot->id1 = i1;
        op[0] = i0;
        op[1] = i1;
        return op + 2;
    }

    /* Level 2: shared lock-free 4-way cache across all threads (single 64B cache line!). */
    SpSharedFcSlot *sfc = sc->sfc;
    uint32_t sfc_bucket = 0;
    if (__builtin_expect(sfc != NULL, 1)) {
        sfc_bucket = (uint32_t)((hash_u64(k8) & sc->sfc_mask) & ~3u);
        for (uint32_t p = 0; p < 4u; ++p) {
            uint64_t sk = atomic_load_explicit(&sfc[sfc_bucket + p].key8, memory_order_acquire);
            if (sk == k8) {
                int32_t i0 = sfc[sfc_bucket + p].id0;
                int32_t i1 = sfc[sfc_bucket + p].id1;
                slot->key8 = k8;
                slot->id0 = i0;
                slot->id1 = i1;
                op[0] = i0;
                op[1] = i1;
                return op + 1 + (i1 >= 0);
            }
            if (sk == 0) break;
        }
    }

    uint64_t h8 = hash_u64(k8 ^ ((uint64_t)len * 0x9e3779b97f4a7c15ULL));
    h8 = h8 ? h8 : 1ULL;
    int32_t *op_before = op;
    if (sp_wc_lookup_raw(sc->wc, ptr, (uint32_t)len, h8, &op)) {
        size_t n = (size_t)(op - op_before);
        if (n == 1) {
            slot->key8 = k8;
            slot->id0 = op_before[0];
            slot->id1 = -1;
        } else if (n == 2 && op_before[1] >= 0) {
            slot->key8 = k8;
            slot->id0 = op_before[0];
            slot->id1 = op_before[1];
        }
        return op;
    }

    uint8_t norm[48];
    size_t nlen = sp_normalize_short(ptr, len, norm);
    int32_t direct = hot_vocab_find_direct_sp(m, norm, (uint32_t)nlen, ptr, len, all_ascii);
    if (__builtin_expect(direct >= 0, 1)) {
        slot->key8 = k8;
        slot->id0 = direct;
        slot->id1 = -1;
        if (sfc) sp_sfc_publish(sfc, sfc_bucket, k8, direct, -1);
        *op++ = direct;
        return op;
    }

    int32_t syms[8];
    size_t n = all_ascii ? bpe_short_sp_ascii(m, ptr, len, syms) : bpe_short_sp_utf8(m, ptr, len, syms);
    if (n == 1) {
        slot->key8 = k8;
        slot->id0 = syms[0];
        slot->id1 = -1;
        if (sfc) sp_sfc_publish(sfc, sfc_bucket, k8, syms[0], -1);
        *op++ = syms[0];
    } else if (n == 2 && syms[1] >= 0) {
        slot->key8 = k8;
        slot->id0 = syms[0];
        slot->id1 = syms[1];
        if (sfc) sp_sfc_publish(sfc, sfc_bucket, k8, syms[0], syms[1]);
        op[0] = syms[0];
        op[1] = syms[1];
        op += 2;
    } else if (n > 0) {
        sp_wc_store(sc->wc, ptr, (uint32_t)len, h8, syms, n);
        memcpy(op, syms, n * sizeof(int32_t));
        op += n;
    }
    return op;
}

HALO_NOINLINE int32_t *hot_emit_sp_flc_miss(
    const BpeModel *m,
    const uint8_t *ptr,
    size_t len,
    uint64_t k0,
    uint64_t k1,
    SpLongSlot *slot,
    SpThreadCaches *sc,
    int32_t *op
) {
    /* Level 2: shared lock-free 4-way cache across all threads (1, 2, or 3 tokens!). */
    SpSharedLongSlot *sflc = sc->sflc;
    uint32_t sflc_bucket = 0;
    if (__builtin_expect(sflc != NULL, 1)) {
        uint64_t sh = hash_u64(k0 ^ (k1 * 0xbf58476d1ce4e5b9ULL));
        sflc_bucket = (uint32_t)((sh & sc->sflc_mask) & ~3u);
        for (uint32_t p = 0; p < 4u; ++p) {
            uint32_t sn = atomic_load_explicit(&sflc[sflc_bucket + p].n, memory_order_acquire);
            if (sn == 0) break;
            if (sn <= 3u && sflc[sflc_bucket + p].k0 == k0 && sflc[sflc_bucket + p].k1 == k1) {
                int32_t i0 = sflc[sflc_bucket + p].id0;
                int32_t i1 = sflc[sflc_bucket + p].id1;
                int32_t i2 = sflc[sflc_bucket + p].id2;
                slot->k0 = k0;
                slot->k1 = k1;
                slot->id0 = i0;
                slot->id1 = i1;
                slot->id2 = i2;
                slot->n = sn;
                op[0] = i0;
                op[1] = i1;
                op[2] = i2;
                return op + sn;
            }
        }
    }

    bool all_ascii = ((k0 | k1) & 0x8080808080808080ULL) == 0;
    uint64_t h = hash_bytes(ptr, len);
    int32_t *op_before = op;
    if (sp_wc_lookup_raw(sc->wc, ptr, (uint32_t)len, h, &op)) {
        size_t n = (size_t)(op - op_before);
        if (n >= 1 && n <= 3) {
            slot->k0 = k0;
            slot->k1 = k1;
            slot->id0 = op_before[0];
            slot->id1 = (n >= 2) ? op_before[1] : -1;
            slot->id2 = (n == 3) ? op_before[2] : -1;
            slot->n = (uint32_t)n;
        }
        return op;
    }

    uint8_t norm[48];
    size_t nlen = sp_normalize_short(ptr, len, norm);
    int32_t direct = hot_vocab_find_direct_sp(m, norm, (uint32_t)nlen, ptr, len, all_ascii);
    if (direct >= 0) {
        slot->k0 = k0;
        slot->k1 = k1;
        slot->id0 = direct;
        slot->id1 = -1;
        slot->id2 = -1;
        slot->n = 1;
        if (sflc) sp_sflc_publish(sflc, sflc_bucket, k0, k1, direct, -1, -1, 1);
        *op++ = direct;
        return op;
    }

    int32_t syms[16];
    size_t n = all_ascii ? bpe_short_sp_ascii(m, ptr, len, syms) : bpe_short_sp_utf8(m, ptr, len, syms);
    if (n == 1) {
        slot->k0 = k0;
        slot->k1 = k1;
        slot->id0 = syms[0];
        slot->id1 = -1;
        slot->id2 = -1;
        slot->n = 1;
        if (sflc) sp_sflc_publish(sflc, sflc_bucket, k0, k1, syms[0], -1, -1, 1);
        *op++ = syms[0];
    } else if (n == 2) {
        slot->k0 = k0;
        slot->k1 = k1;
        slot->id0 = syms[0];
        slot->id1 = syms[1];
        slot->id2 = -1;
        slot->n = 2;
        if (sflc) sp_sflc_publish(sflc, sflc_bucket, k0, k1, syms[0], syms[1], -1, 2);
        op[0] = syms[0];
        op[1] = syms[1];
        op += 2;
    } else if (n == 3) {
        slot->k0 = k0;
        slot->k1 = k1;
        slot->id0 = syms[0];
        slot->id1 = syms[1];
        slot->id2 = syms[2];
        slot->n = 3;
        if (sflc) sp_sflc_publish(sflc, sflc_bucket, k0, k1, syms[0], syms[1], syms[2], 3);
        op[0] = syms[0];
        op[1] = syms[1];
        op[2] = syms[2];
        op += 3;
    } else if (n > 0) {
        sp_wc_store(sc->wc, ptr, (uint32_t)len, h, syms, n);
        memcpy(op, syms, n * sizeof(int32_t));
        op += n;
    }
    return op;
}

HALO_NOINLINE int32_t *hot_emit_sp_long_piece(
    const BpeModel *m, const uint8_t *ptr, size_t len, SpThreadCaches *sc, int32_t *op
) {
    if (len <= WC_MAX_KEY) {
        uint64_t h = hash_bytes(ptr, len);
        if (sp_wc_lookup_raw(sc->wc, ptr, (uint32_t)len, h, &op)) return op;
        int32_t syms[64];
        uint8_t or_all = 0;
        for (size_t i = 0; i < len; ++i) or_all |= ptr[i];
        size_t n = (or_all < 0x80) ? bpe_short_sp_ascii(m, ptr, len, syms) : bpe_short_sp_utf8(m, ptr, len, syms);
        if (n > 0) {
            sp_wc_store(sc->wc, ptr, (uint32_t)len, h, syms, n);
            memcpy(op, syms, n * sizeof(int32_t));
            op += n;
        }
        return op;
    }

    HeapScratch *hs = sc->hs;
    hs->syms.len = 0;
    i32_reserve(&hs->syms, len);
    int32_t *dst = hs->syms.data;
    size_t n = 0;
    size_t i = 0;
    while (i < len) {
        uint8_t b = ptr[i];
        if (__builtin_expect(b < 0x80, 1)) {
            int32_t id = m->sp_ascii_to_id[b];
            dst[n++] = (id >= 0) ? id : m->byte_to_id[b];
            ++i;
        } else {
            uint32_t cp = 0;
            size_t step = decode_utf8(ptr + i, len - i, &cp);
            int32_t id = vocab_find(&m->vocab, ptr + i, (uint32_t)step, hash_bytes(ptr + i, step));
            if (id >= 0) {
                dst[n++] = id;
            } else {
                for (size_t k = 0; k < step; ++k) dst[n++] = m->byte_to_id[ptr[i + k]];
            }
            i += step;
        }
    }
    hs->syms.len = n;
    if (n <= 64) {
        uint32_t prank[64];
        int32_t pmerged[64];
        for (size_t k = 0; k + 1 < n; ++k) sp_set_pair(m, hs->syms.data, prank, pmerged, k);
        bpe_short_sp_loop(m, hs->syms.data, prank, pmerged, &n);
        hs->syms.len = n;
    } else {
        bpe_heap_run(m, hs);
        n = hs->syms.len;
    }
    if (n > 0) {
        memcpy(op, hs->syms.data, n * sizeof(int32_t));
        op += n;
    }
    return op;
}
