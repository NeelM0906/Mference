#pragma once
#include "mference_qsa.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <vector>

namespace mf_qsa {
// Each layer has its own committed history. A group spans four consecutive
// logical ranks. Slots at the front retain the beginning of the document.
// The latest ring is followed by space for the union of this batch's picks.
struct layer {
    mference_qsa_io io {};
    ggml_tensor * k = nullptr;
    ggml_tensor * v = nullptr;
    uint32_t ordinal = 0, sealed = 0, hand = 0;
    std::vector<int32_t> slots, tags;
    std::vector<uint32_t> used;
    uint32_t step = 0;
    std::vector<uint8_t> page;
    bool failed = false;

    void reset() {
        sealed = prefix;
        hand = step = 0;
        std::fill(slots.begin(), slots.end(), -1);
        std::fill(tags.begin(), tags.end(), -1);
        std::fill(used.begin(), used.end(), 0);
    }

    bool run(ggml_tensor * dst) {
        const auto * sel = dst->src[0];
        const auto * ranks = dst->src[1];
        const auto * positions = (const int64_t *) ranks->data;
        const int64_t nq = sel->ne[1];
        const uint32_t ring = io.hot - prefix;
        if (failed || !k || !v || !io.transfer || !nq || nq > io.batch ||
            positions[0] < 0 || positions[nq-1] >= io.limit || dst->ne[0] != k->ne[1] ||
            k->nb[1] != v->nb[1] || !ggml_is_contiguous(sel)) { return false; }
        if (positions[0] == 0) { reset(); }
        if (positions[0] && positions[0] < sealed && sealed > prefix) { return false; }
        for (int64_t i = 1; i < nq; ++i) {
            if (positions[i] != positions[0] + i) { return false; }
        }
        const uint32_t end = (uint32_t) (positions[nq-1] + 1);
        const size_t stride = k->nb[1], span = stride * 64;
        if (page.empty()) {
            page.resize(2*span);
            slots.resize((io.limit+3)/4, -1);
            tags.resize(io.batch * 512, -1);
            used.resize(tags.size(), 0);
            sealed = prefix;
        }
        // No draft or recent row is written here. The page is at least
        // one full recent window behind the current speculative frontier.
        while (sealed + ring < end) {
            const size_t off = stride * physical(sealed, io.hot);
            ggml_backend_tensor_get(k, page.data(), off, span);
            ggml_backend_tensor_get(v, page.data()+span, off, span);
            if (!io.transfer(io.user, ordinal, sealed/64, page.data(), page.size(), true)) { return false; }
            sealed += 64;
        }
        if (++step == 0) { std::fill(used.begin(), used.end(), 0); ++step; }
        const auto * ids = (const int32_t *) sel->data;
        // Pin every cache hit before allocating any miss. Reuse across
        // all query rows without allowing a later row to evict an earlier one.
        std::vector<uint32_t> misses;
        for (int64_t i = 0; i < ggml_nelements(sel); ++i) {
            int32_t id = ids[i];
            if (id < (int32_t)prefix || id >= (int32_t)sealed || id % 4 != 0) { continue; }
            const auto slot = slots[id/4];
            if (slot >= 0) { used[slot] = step; }
            else { misses.push_back(id/4); }
        }
        std::sort(misses.begin(), misses.end());
        misses.erase(std::unique(misses.begin(), misses.end()), misses.end());
        uint32_t loaded = UINT32_MAX;
        for (auto group : misses) {
            if (loaded != group/16) {
                loaded = group/16;
                if (!io.transfer(io.user, ordinal, loaded, page.data(), page.size(), false)) { return false; }
            }
            size_t attempts = 0;
            while (used[hand] == step) {
                if (++attempts > tags.size()) { return false; }
                hand = (hand+1) % tags.size();
            }
            if (tags[hand] >= 0) { slots[tags[hand]] = -1; }
            slots[group] = hand;
            tags[hand] = group;
            used[hand] = step;
            const size_t at = (io.hot + hand*4) * stride;
            const auto * src = page.data() + (group % 16) * 4 * stride;
            ggml_backend_tensor_set(k, src, at, 4*stride);
            ggml_backend_tensor_set(v, src+span, at, 4*stride);
            hand = (hand+1) % tags.size();
        }
        auto * mask = (uint16_t *) dst->data;
        std::fill_n(mask, ggml_nelements(dst), uint16_t(0xfc00));
        for (int64_t q = 0; q < nq; ++q) {
            for (int64_t j = 0; j < sel->ne[0]; ++j) {
                const int32_t rank = ids[q*sel->ne[0]+j];
                if (rank < 0 || rank > positions[q]) { continue; } // padding or future
                uint32_t row = physical(rank, io.hot);
                if (rank >= (int32_t)prefix && rank < (int32_t)sealed) {
                    const int32_t slot = slots[rank/4];
                    if (slot < 0 || used[slot] != step) { return false; }
                    row = io.hot + 4 * slot + rank%4;
                }
                if (row >= dst->ne[0]) { return false; }
                mask[q*dst->ne[0]+row] = 0;
            }
        }
        return true;
    }

    static void select(ggml_tensor * dst, int ith, int, void * data) {
        if (ith) { return; }
        auto & self = *(layer *)data;
        try { if (self.run(dst)) { return; } } catch (...) {}
        self.failed = true;
        std::fill_n((uint16_t *)dst->data, ggml_nelements(dst), uint16_t(0xfc00));
    }
};
} // namespace mf_qsa
