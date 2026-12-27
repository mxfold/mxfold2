#pragma once

#include <string>
#include <vector>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "pair_matrix.h"

class PositionalNearestNeighbor
{
    public:
        using ScoreType = float;

    private:
        template<int D> using ParamType = pybind11::detail::unchecked_reference<float, D> ;
        template<int D> using CountType = pybind11::detail::unchecked_mutable_reference<float, D> ;

    public:
        PositionalNearestNeighbor(const std::string& seq, pybind11::object obj);
        ~PositionalNearestNeighbor() {};

        ScoreType score_hairpin(size_t i, size_t j) const;
        ScoreType score_single_loop(size_t i, size_t j, size_t k, size_t l) const;
        ScoreType score_helix(size_t i, size_t j, size_t m) const;
        ScoreType score_multi_loop(size_t i, size_t j) const;
        ScoreType score_multi_paired(size_t i, size_t j) const;
        ScoreType score_multi_unpaired(size_t i, size_t j) const;
        ScoreType score_external_zero() const { return 0.0; }
        ScoreType score_external_paired(size_t i, size_t j) const;
        ScoreType score_external_unpaired(size_t i, size_t j) const;

        void count_hairpin(size_t i, size_t j, ScoreType v);
        void count_single_loop(size_t i, size_t j, size_t k, size_t l, ScoreType v);
        void count_helix(size_t i, size_t j, size_t m, ScoreType v);
        void count_multi_loop(size_t i, size_t j, ScoreType v);
        void count_multi_paired(size_t i, size_t j, ScoreType v);
        void count_multi_unpaired(size_t i, size_t j, ScoreType v);
        void count_external_zero(ScoreType v) { }
        void count_external_paired(size_t i, size_t j, ScoreType v);
        void count_external_unpaired(size_t i, size_t j, ScoreType v);

    private:
        PairScoreMatrix score_basepair_;
        PairCountMatrix count_basepair_;
        PairScoreMatrix score_helix_stacking_;
        PairCountMatrix count_helix_stacking_;
        PairScoreMatrix score_mismatch_external_;
        PairCountMatrix count_mismatch_external_;
        PairScoreMatrix score_mismatch_hairpin_;
        PairCountMatrix count_mismatch_hairpin_;
        PairScoreMatrix score_mismatch_internal_;
        PairCountMatrix count_mismatch_internal_;
        PairScoreMatrix score_mismatch_multi_;
        PairCountMatrix count_mismatch_multi_;

        PairScoreMatrix score_base_hairpin_;
        PairCountMatrix count_base_hairpin_;
        PairScoreMatrix score_base_internal_;
        PairCountMatrix count_base_internal_;
        PairScoreMatrix score_base_multi_;
        PairCountMatrix count_base_multi_;
        PairScoreMatrix score_base_external_;
        PairCountMatrix count_base_external_;

        ParamType<1> score_hairpin_length_;
        CountType<1> count_hairpin_length_;
        ParamType<1> score_bulge_length_;
        CountType<1> count_bulge_length_;
        ParamType<1> score_internal_length_;
        CountType<1> count_internal_length_;
        ParamType<2> score_internal_explicit_;
        CountType<2> count_internal_explicit_;
        ParamType<1> score_internal_symmetry_;
        CountType<1> count_internal_symmetry_;
        ParamType<1> score_internal_asymmetry_;
        CountType<1> count_internal_asymmetry_;
        ParamType<1> score_helix_length_;
        CountType<1> count_helix_length_;

        ParamType<1> score_multi_base_;
        CountType<1> count_multi_base_;
        ParamType<1> score_multi_paired_;
        CountType<1> count_multi_paired_;
        ParamType<1> score_external_paired_;
        CountType<1> count_external_paired_;

    public:
        const u_int32_t MAX_HAIRPIN_LENGTH;
        const u_int32_t MAX_BULGE_LENGTH;
        const u_int32_t MAX_INTERNAL_LENGTH;
        const u_int32_t MAX_SINGLE_LENGTH;
        const u_int32_t MAX_INTERNAL_SYMMETRIC_LENGTH;
        const u_int32_t MAX_INTERNAL_ASYMMETRY;
        const u_int32_t MAX_INTERNAL_EXPLICIT_LENGTH;
        const u_int32_t MAX_HELIX_LENGTH;
};
