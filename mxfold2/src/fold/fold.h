#pragma once

#include <vector>
#include <string>
#include <tuple>
#include <variant>
#include <memory>
#include <unordered_map>
#include "trimatrix.h"
#include "base_encoding.h"
using namespace std::literals::string_literals;

class Fold
{
    public:
        struct Options
        {
            enum {
                UNPAIRED  =  0u, // 'x'
                ANY       = -1u, // '.'
                PAIRED_L  = -2u, // '<'
                PAIRED_R  = -3u, // '>'
                PAIRED_LR = -4u, // '|'
            };

            //size_t seq_len;
            size_t min_hairpin;
            size_t max_internal;
            size_t max_helix;
            float bpp_cutoff = 0.01f;
            mutable std::vector<u_int32_t> stru;
            bool use_margin;
            std::vector<u_int32_t> ref;
            float pos_paired;
            float neg_paired;
            float pos_unpaired;
            float neg_unpaired;
            std::vector<float> score_paired_position_;
            std::vector<std::vector<bool>> allowed_pairs_;  // ASCII base pairs (backward compatible)
            std::unordered_map<uint32_t, bool> extended_pairs_;  // Unicode base pairs (hash map)
            std::shared_ptr<BaseEncoding> encoding_;  // Shared encoding for base ID conversion
            bool use_extended_pairs_;  // Flag to use extended pairing

            Options() :
                min_hairpin(3),
                max_internal(30),
                max_helix(30),
                pos_paired(0), neg_paired(0),
                pos_unpaired(0), neg_unpaired(0),
                use_margin(false),
                allowed_pairs_(256, std::vector<bool>(256, false)),
                encoding_(nullptr),
                use_extended_pairs_(false)
            {
            }

            Options& min_hairpin_loop_length(size_t s)
            {
                this->min_hairpin = s;
                return *this;
            }

            Options& max_internal_loop_length(size_t s)
            {
                this->max_internal = s;
                return *this;
            }

            Options& max_helix_length(size_t s)
            {
                this->max_helix = s;
                return *this;
            }

            Options& constraints(const std::vector<u_int32_t>& s)
            {
                this->stru = s;
                return *this;
            }

            Options& margin_terms(const std::vector<u_int32_t>& ref,
                        float pos_paired=0, float neg_paired=0, float pos_unpaired=0, float neg_unpaired=0)
            {
                this->use_margin = pos_paired!=0 || neg_paired!=0 || pos_unpaired!=0 || neg_unpaired!=0;
                this->ref = ref;
                this->pos_paired = pos_paired;
                this->neg_paired = neg_paired;
                this->pos_unpaired = pos_unpaired;
                this->neg_unpaired = neg_unpaired;
                return *this;
            }

            Options& score_paired_position(const std::vector<float>& sc)
            {
                if (sc.size() > 0)
                    this->score_paired_position_ = sc;
                return *this;
            }

            Options& set_allowed_pair(unsigned char x, unsigned char y)
            {
                x = BaseEncoding::to_lower(x);
                y = BaseEncoding::to_lower(y);
                allowed_pairs_[x][y] = allowed_pairs_[y][x] = true;
                return *this;
            }

            // Set extended pair using base IDs (for Unicode support)
            Options& set_extended_pair(base_id x, base_id y, bool allowed = true)
            {
                x = BaseEncoding::to_lower(x);
                y = BaseEncoding::to_lower(y);
                uint32_t key1 = (static_cast<uint32_t>(x) << 16) | y;
                uint32_t key2 = (static_cast<uint32_t>(y) << 16) | x;
                // Both orientations describe the same pair. An explicit
                // denial wins even when a reverse entry is visited later.
                auto it = extended_pairs_.find(key1);
                if (it != extended_pairs_.end() && !it->second)
                    return *this;
                extended_pairs_[key1] = allowed;
                extended_pairs_[key2] = allowed;
                return *this;
            }

            // Set encoding for extended base support
            Options& set_encoding(std::shared_ptr<BaseEncoding> enc)
            {
                encoding_ = enc;
                return *this;
            }

            // Get encoding (creates default if not set)
            const BaseEncoding& get_encoding() const
            {
                if (encoding_) {
                    return *encoding_;
                }
                return get_global_encoding();
            }

            // Set whether to use extended pairing rules
            Options& use_extended_pairs(bool use)
            {
                this->use_extended_pairs_ = use;
                return *this;
            }

            // Check if extended pairing is enabled
            bool use_extended() const
            {
                return use_extended_pairs_;
            }

            auto additional_paired_score(u_int32_t i, uint32_t j) const
            {
                auto s = 0.0f;
                if (use_margin && i < ref.size() && j < ref.size())
                    s += ref[i]==j ? -pos_paired : neg_paired;
                if (score_paired_position_.size() > 0
                    && i > 0 && j > 0
                    && (i-1) < score_paired_position_.size()
                    && (j-1) < score_paired_position_.size())
                    s += score_paired_position_[i-1] + score_paired_position_[j-1];
                return s;
            }

            auto make_constraint(const std::string& seq, bool canonical_only=true) const
                -> std::pair<std::vector<std::vector<bool>>, std::vector<std::vector<bool>>>;
            // Extended version for Zuker using base_id for Unicode support
            auto make_constraint_extended(const std::string& seq, bool canonical_only=true) const
                -> std::pair<std::vector<std::vector<bool>>, std::vector<std::vector<bool>>>;
            auto make_constraint_lin(const std::string& seq, std::string alphabests="acguACGU"s, bool canonical_only=true) const
                -> std::tuple<std::vector<std::vector<u_int32_t>>, std::vector<u_int32_t>, std::vector<bool>>;
            // Extended version using base_id for Unicode support
            auto make_constraint_lin_extended(const std::string& seq, bool canonical_only=true) const
                -> std::tuple<std::unordered_map<base_id, std::vector<u_int32_t>>, std::vector<u_int32_t>, std::vector<bool>, std::vector<base_id>>;
            auto make_additional_scores(size_t L) const
                -> std::tuple<TriMatrix<float>, std::vector<std::vector<float>>>;
            bool allow_paired(char x, char y) const;
            bool allow_paired(const std::string& seq, u_int32_t i, u_int32_t j) const;
            // Two modified partners must each accept the other parent.
            bool allow_paired_extended(base_id x, base_id y) const;
            bool allow_paired_extended(const std::vector<base_id>& seq_ids, u_int32_t i, u_int32_t j) const;
        };

    public:
        static auto parse_paren(const std::string& paren) 
            -> std::vector<u_int32_t>;
        static auto make_paren(const std::vector<u_int32_t>& p) -> std::string;
};
