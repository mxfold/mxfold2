#include <iostream>
#include <algorithm>
#include <cctype>
#include <limits>
#include <queue>
#include <stack>
#include <cassert>
#include <cmath>
#ifdef USE_OPENMP
#include <omp.h>
#endif
#include "linfold.h"

// Threshold constants for OpenMP parallelization
namespace {
    // Parallelization threshold for hash map loops (overhead dominates if too small)
    constexpr size_t PARALLEL_LOOP_THRESHOLD = 16;
    // Parallelization threshold for beam_prune (requires larger size)
    constexpr size_t BEAM_PRUNE_PARALLEL_THRESHOLD = 256;

    // Missing outside scores belong to pruned states. Reading their beta
    // with operator[] would reinsert them and expand future BPP rows.
    template <class Row>
    auto beta_or_pruned(const Row& row, u_int32_t key)
    {
        const auto it = row.find(key);
        using Score = decltype(it->second.beta);
        return it == row.end() ? std::numeric_limits<Score>::lowest() : it->second.beta;
    }
}

template < typename P, typename S >
auto
LinFold<P,S>::Options::
make_constraint(const std::string& seq, std::string alphabets /*="acgu"s*/, bool canonical_only /*=true*/) const
    -> std::tuple<std::vector<std::vector<u_int32_t>>, std::vector<u_int32_t>, std::vector<bool>>
{
    const auto L = seq.size();
    //std::vector<u_int32_t> stru(L+1, Options::ANY);
    //std::copy(std::begin(this->stru), std::end(this->stru), std::begin(stru));
    if (stru.size() == 0)
        stru.resize(L+1, Options::ANY);

    for (auto i=L; i>=1; i--)
    {
        if (stru[i] > 0 && stru[i] <= L) // paired
            if ( (canonical_only && !this->allow_paired(seq[i-1], seq[stru[i]-1])) || // delete non-canonical base-pairs
                    (stru[i] - i <= min_hairpin) ) // delete very short hairpin
                stru[i] = stru[stru[i]] = Options::UNPAIRED;
    }

    std::vector<bool> allow_unpaired_position(L+1, true);
    for (auto i=1; i<=L; i++)
        allow_unpaired_position[i] = stru[i]==Options::ANY || stru[i]==Options::UNPAIRED;

    std::vector<u_int32_t> allow_unpaired_range(L+1, 0);
    auto firstpair = L+1;
    for (auto i=L; i>=1; i--)
    {
        allow_unpaired_range[i] = firstpair;
        if (!allow_unpaired_position[i])
            firstpair = i;
    }

    std::vector<std::vector<u_int32_t>> next_pair(256);
    for (auto nuc: alphabets)
    {
        next_pair[nuc].resize(L+1, 0);
        auto next = 0;
        for (auto j=L; j>=1; j--)
        {
            next_pair[nuc][j] = next;
            if (stru[j] != Options::UNPAIRED && this->allow_paired(seq[j-1], nuc))
                next = j;
        }
    }

    return { next_pair, allow_unpaired_range, allow_unpaired_position };
}

template < typename P, typename S >
LinFold<P, S>::
LinFold(std::unique_ptr<P>&& p)
    : param_(std::move(p))
{

}

template < typename P, typename S >
bool
LinFold<P, S>::State::
update_max(S new_v, TBType tt, u_int32_t k)
{
    using ScoreType = S;
    static const ScoreType NEG_INF2 = std::numeric_limits<ScoreType>::lowest()/1e10;
    if (this->score < new_v && NEG_INF2 < new_v)
    {
        this->score = new_v;
        this->manner = tt;
        this->ptr = k;
        return true;
    }
    return false;
}

template < typename P, typename S >
bool 
LinFold<P, S>::State::
update_max(S new_v, TBType tt, u_int16_t p, u_int16_t q)
{
    using ScoreType = S;
    static const ScoreType NEG_INF2 = std::numeric_limits<ScoreType>::lowest()/1e10;
    if (this->score < new_v && NEG_INF2 < new_v)
    {
        this->score = new_v;
        this->manner = tt;
        this->ptr = std::make_pair(p, q);
        return true;
    }
    return false;
}

template < typename P, typename S >
auto
LinFold<P, S>::
beam_prune(std::unordered_map<u_int32_t, State>& states, u_int32_t beam_size) -> ScoreType
{
    static const ScoreType NEG_INF2 = std::numeric_limits<ScoreType>::lowest()/1e10;
    if (states.size() <= beam_size) return NEG_INF2;

    const size_t n = states.size();

    // Convert hash map to vector (for parallel access)
    std::vector<std::pair<u_int32_t, ScoreType>> state_vec;
    state_vec.reserve(n);
    for (const auto& [i, st] : states)
        state_vec.emplace_back(i, st.score);

    std::vector<std::pair<ScoreType, u_int32_t>> v(n);

    // Parallelize score computation (only for large sizes)
#ifdef USE_OPENMP
    #pragma omp parallel for schedule(static) if(n >= BEAM_PRUNE_PARALLEL_THRESHOLD)
#endif
    for (size_t idx = 0; idx < n; ++idx)
    {
        auto i = state_vec[idx].first;
        auto st_score = state_vec[idx].second;
        auto k = i - 1;
        ScoreType newscore = std::numeric_limits<ScoreType>::lowest();
        if (k == 0)
            newscore = st_score;
        else if (Fv_[k].score > NEG_INF2)
            newscore = Fv_[k].score + st_score;
        v[idx] = {newscore, i};
    }

    // Keep at most beam_size states even when every score is tied.
    // Select the top beam in expected O(candidate count), without sorting
    // all queued candidates when many positions share the next partner.
    auto cutoff = std::begin(v) + beam_size - 1;
    std::nth_element(std::begin(v), cutoff, std::end(v), [](const auto& x, const auto& y) {
        return x.first != y.first ? x.first > y.first : x.second < y.second;
    });
    auto th = cutoff->first;
    for (size_t rank = beam_size; rank < v.size(); ++rank)
        states.erase(v[rank].second);
    if (states.bucket_count() > 2 * static_cast<size_t>(beam_size))
        states.rehash(beam_size);

    return th;
}

template < typename P, typename S >
auto 
LinFold<P, S>::
compute_viterbi(const std::string& seq, const Options& opts) -> ScoreType
{
    // auto wtime = omp_get_wtime();
    const auto beam_size = opts.beam_size();
    const auto L = seq.size();
    const ScoreType NEG_INF = std::numeric_limits<ScoreType>::lowest();
    Hv_.clear();  Hv_.resize(L+1);
    Cv_.clear();  Cv_.resize(L+1);
    Mv_.clear();  Mv_.resize(L+1);
    M1v_.clear(); M1v_.resize(L+1);
    M2v_.clear(); M2v_.resize(L+1);
    Fv_.clear();  Fv_.resize(L+1);
#ifdef HELIX_LENGTH
    Nv_.clear();  Nv_.resize(L+1);
    Ev_.clear();  Ev_.resize(L+1);
#endif

    const auto [next_pair, allow_unpaired_range, allow_unpaired_position] = opts.make_constraint(seq /*, "acgu"s */);

    // Thread-local buffers for OpenMP parallelization
#ifdef USE_OPENMP
    const int num_threads = omp_get_max_threads();
#else
    const int num_threads = 1;
#endif
    std::vector<ThreadLocalBuffers> tl_buffers(num_threads);

    Fv_[0].update_max(param_->score_external_zero(), TBType::F_START);
    // The main recurrence skips j=1. Only seed all-unpaired prefixes
    // when every position in the prefix may be unpaired.
    for (u_int32_t j=1; j<=2 && j<=L && allow_unpaired_position[j]; ++j)
        Fv_[j].update_max(param_->score_external_unpaired(1, j), TBType::F_UNPAIRED);

    for (auto j=1; j<=L; j++)
    {
        if (opts.stru.size()==0 || opts.stru[j]!=Options::UNPAIRED && opts.stru[j]!=Options::PAIRED_R)
        {
            // find a smallest hairpin loop candidate H(j, k)
            auto k = next_pair[seq[j-1]].size()>0 ? next_pair[seq[j-1]][j] : 0; // nearest k paired with j
            while (k>0 && k-j<=opts.min_hairpin)
                k = next_pair[seq[j-1]][k];
            if (opts.stru.size()>0 && opts.stru[j]<=L && opts.stru[j]>j) k=opts.stru[j]; // use direct base-pair constraint

            if (k>0 && allow_unpaired_range[j]>=k && opts.allow_paired(seq, j, k))
                Hv_[k][j].update_max(param_->score_hairpin(j, k), TBType::H_CLOSING);
        }

        // H: hairpin loops
        if (beam_size > 0) beam_prune(Hv_[j], beam_size);
        {
            const size_t hv_size = Hv_[j].size();
            std::vector<std::pair<u_int32_t, State const*>> hv_entries;
            hv_entries.reserve(hv_size);
            for (const auto& [i, st] : Hv_[j])
                hv_entries.emplace_back(i, &st);

            for (auto& buf : tl_buffers) buf.Hv_updates.clear();

#ifdef USE_OPENMP
            #pragma omp parallel if(hv_size >= PARALLEL_LOOP_THRESHOLD)
#endif
            {
#ifdef USE_OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                auto& local_buf = tl_buffers[tid];

#ifdef USE_OPENMP
                #pragma omp for schedule(static)
#endif
                for (size_t idx = 0; idx < hv_size; ++idx)
                {
                    const auto i = hv_entries[idx].first;
                    const auto& st = *hv_entries[idx].second;

#ifdef HELIX_LENGTH
                    // N -> ( ... ) - same position update
                    auto newscore = st.score + opts.additional_paired_score(i, j);
#ifdef USE_OPENMP
                    #pragma omp critical(update_Nv_j)
#endif
                    Nv_[j][i].update_max(newscore, TBType::N_HAIRPIN_LOOP);
#else
                    // C -> ( ... ) - same position update
                    auto newscore = st.score + opts.additional_paired_score(i, j);
#ifdef USE_OPENMP
                    #pragma omp critical(update_Cv_j)
#endif
                    Cv_[j][i].update_max(newscore, TBType::C_HAIRPIN_LOOP);
#endif

                    // extend H(i, j) to H(i, k) - forward update
                    auto k = next_pair[seq[i-1]].size()>0 ? next_pair[seq[i-1]][j] : 0;
                    if (k>0 && allow_unpaired_range[i]>=k && opts.allow_paired(seq, i, k))
                        local_buf.Hv_updates.emplace_back(k, i, param_->score_hairpin(i, k), TBType::H_CLOSING, 0u);
                }
            }

            // Merge Hv updates
            for (int t = 0; t < num_threads; ++t)
                for (const auto& upd : tl_buffers[t].Hv_updates)
                    Hv_[upd.target_j][upd.key].update_max(upd.score, upd.manner, std::get<u_int32_t>(upd.ptr));
        }
        if (j==1) continue; // TODO: really need this line?

        // M: multi loop candidates
        if (beam_size > 0) beam_prune(Mv_[j], beam_size);
        {
            const size_t mv_size = Mv_[j].size();
            std::vector<std::pair<u_int32_t, State const*>> mv_entries;
            mv_entries.reserve(mv_size);
            for (const auto& [i, st] : Mv_[j])
                mv_entries.emplace_back(i, &st);

            for (auto& buf : tl_buffers) buf.Mv_updates.clear();

#ifdef USE_OPENMP
            #pragma omp parallel if(mv_size >= PARALLEL_LOOP_THRESHOLD)
#endif
            {
#ifdef USE_OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                auto& local_buf = tl_buffers[tid];

#ifdef USE_OPENMP
                #pragma omp for schedule(static)
#endif
                for (size_t idx = 0; idx < mv_size; ++idx)
                {
                    const auto i = mv_entries[idx].first;
                    const auto& st = *mv_entries[idx].second;

#ifdef HELIX_LENGTH
                    // N -> ( M ) - same position update
                    auto newscore = st.score + param_->score_multi_loop(i, j) + opts.additional_paired_score(i, j);
#ifdef USE_OPENMP
                    #pragma omp critical(update_Nv_j)
#endif
                    Nv_[j][i].update_max(newscore, TBType::N_MULTI_LOOP);
#else
                    // C -> ( M ) - same position update
                    auto newscore = st.score + param_->score_multi_loop(i, j) + opts.additional_paired_score(i, j);
#ifdef USE_OPENMP
                    #pragma omp critical(update_Cv_j)
#endif
                    Cv_[j][i].update_max(newscore, TBType::C_MULTI_LOOP);
#endif

                    // extend M(i, j) to M(i, k) - forward update
                    auto k = next_pair[seq[i-1]].size()>0 ? next_pair[seq[i-1]][j] : 0;
                    auto [l1, l2] = std::get<1>(st.ptr);
                    if (k>0 && allow_unpaired_range[j]>=k && opts.allow_paired(seq, i, k))
                    {
                        auto newscore_ext = st.score + param_->score_multi_unpaired(j+1, k-1);
                        local_buf.Mv_updates.emplace_back(k, i, newscore_ext, TBType::M_CLOSING, l1, static_cast<u_int16_t>(l2+k-j));
                    }
                }
            }

            // Merge Mv updates
            for (int t = 0; t < num_threads; ++t)
                for (const auto& upd : tl_buffers[t].Mv_updates)
                {
                    auto [p1, p2] = std::get<std::pair<u_int16_t, u_int16_t>>(upd.ptr);
                    Mv_[upd.target_j][upd.key].update_max(upd.score, upd.manner, p1, p2);
                }
        }

#ifdef HELIX_LENGTH
        // N: isolated closed loops
        if (beam_size > 0) beam_prune(Nv_[j], beam_size);
        {
            const size_t nv_size = Nv_[j].size();
            std::vector<std::pair<u_int32_t, State const*>> nv_entries;
            nv_entries.reserve(nv_size);
            for (const auto& [i, st] : Nv_[j])
                nv_entries.emplace_back(i, &st);

            for (auto& buf : tl_buffers) buf.Cv_updates.clear();

#ifdef USE_OPENMP
            #pragma omp parallel if(nv_size >= PARALLEL_LOOP_THRESHOLD)
#endif
            {
#ifdef USE_OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                auto& local_buf = tl_buffers[tid];

#ifdef USE_OPENMP
                #pragma omp for schedule(static)
#endif
                for (size_t idx = 0; idx < nv_size; ++idx)
                {
                    const auto i = nv_entries[idx].first;
                    const auto& st = *nv_entries[idx].second;

                    // E -> N ; terminal of extended helix - same position update
#ifdef USE_OPENMP
                    #pragma omp critical(update_Ev_j)
#endif
                    Ev_[j][i].update_max(st.score, TBType::E_TERMINAL);

                    if (opts.max_helix > 0)
                    {
                        // C -> N ; isolated base-pair - same position update
#ifdef USE_OPENMP
                        #pragma omp critical(update_Cv_j)
#endif
                        Cv_[j][i].update_max(st.score+param_->score_helix(i, j, 1), TBType::C_TERMINAL);

                        // C -> ((( N ))) ; helix (< max_helix_length) - forward update
                        ScoreType lp = ScoreType(0.);
                        for (u_int32_t m=2; m<=opts.max_helix; m++)
                        {
                            if (i-(m-1)<1 || j+(m-1)>L || !opts.allow_paired(seq, i-(m-1), j+(m-1))) break;
                            lp += opts.additional_paired_score(i-(m-1), j+(m-1));
                            auto newscore = st.score + param_->score_helix(i-(m-1), j+(m-1), m) + lp;
                            local_buf.Cv_updates.emplace_back(j+(m-1), i-(m-1), newscore, TBType::C_HELIX, m);
                        }
                    }
                }
            }

            // Merge Cv updates (from N loop)
            for (int t = 0; t < num_threads; ++t)
                for (const auto& upd : tl_buffers[t].Cv_updates)
                    Cv_[upd.target_j][upd.key].update_max(upd.score, upd.manner, std::get<u_int32_t>(upd.ptr));
        }

        // E: extended helices
        if (beam_size > 0) beam_prune(Ev_[j], beam_size);
        {
            const size_t ev_size = Ev_[j].size();
            std::vector<std::pair<u_int32_t, State const*>> ev_entries;
            ev_entries.reserve(ev_size);
            for (const auto& [i, st] : Ev_[j])
                ev_entries.emplace_back(i, &st);

            for (auto& buf : tl_buffers) { buf.Ev_updates.clear(); buf.Cv_updates.clear(); }

#ifdef USE_OPENMP
            #pragma omp parallel if(ev_size >= PARALLEL_LOOP_THRESHOLD)
#endif
            {
#ifdef USE_OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                auto& local_buf = tl_buffers[tid];

#ifdef USE_OPENMP
                #pragma omp for schedule(static)
#endif
                for (size_t idx = 0; idx < ev_size; ++idx)
                {
                    const auto i = ev_entries[idx].first;
                    const auto& st = *ev_entries[idx].second;

                    // E -> ( E ) ; extended helix longer than max_helix_length - forward update
                    if (i-1>=1 && j+1<=L && opts.allow_paired(seq, i-1, j+1))
                    {
                        auto newscore = st.score + param_->score_single_loop(i-1, j+1, i, j) + opts.additional_paired_score(i-1, j+1);
                        local_buf.Ev_updates.emplace_back(j+1, i-1, newscore, TBType::E_HELIX, 0u);
                    }

                    if (opts.max_helix > 0)
                    {
                        // C -> ((( E ))) ; helix (= max_helix_length) - forward update
                        ScoreType lp = ScoreType(0.);
                        u_int32_t m;
                        for (m=2; m<=opts.max_helix; m++)
                        {
                            if (i-(m-1)<1 || j+(m-1)>L || !opts.allow_paired(seq, i-(m-1), j+(m-1))) break;
                            lp += opts.additional_paired_score(i-(m-1), j+(m-1));
                        }
                        if (m>opts.max_helix && i-(m-1)>=1 && j+(m-1)<=L && opts.allow_paired(seq, i-(m-1), j+(m-1)))
                        {
                            lp += opts.additional_paired_score(i-(m-1), j+(m-1));
                            auto newscore = st.score + param_->score_helix(i-(m-1), j+(m-1), m) + lp;
                            local_buf.Cv_updates.emplace_back(j+(m-1), i-(m-1), newscore, TBType::C_HELIX_E, m);
                        }
                    }
                    else
                    {
                        // same position update
#ifdef USE_OPENMP
                        #pragma omp critical(update_Cv_j)
#endif
                        Cv_[j][i].update_max(st.score, TBType::C_HELIX_E, 1);
                    }
                }
            }

            // Merge Ev, Cv updates (from E loop)
            for (int t = 0; t < num_threads; ++t)
            {
                for (const auto& upd : tl_buffers[t].Ev_updates)
                    Ev_[upd.target_j][upd.key].update_max(upd.score, upd.manner, std::get<u_int32_t>(upd.ptr));
                for (const auto& upd : tl_buffers[t].Cv_updates)
                    Cv_[upd.target_j][upd.key].update_max(upd.score, upd.manner, std::get<u_int32_t>(upd.ptr));
            }
        }
#endif

        // C: closed loops
        if (beam_size > 0) beam_prune(Cv_[j], beam_size);

        // Convert hash map to vector for parallelization
        const size_t cv_size = Cv_[j].size();
        std::vector<std::pair<u_int32_t, State const*>> cv_entries;
        cv_entries.reserve(cv_size);
        for (const auto& [i, st] : Cv_[j])
            cv_entries.emplace_back(i, &st);

        // Update M1, M2, F (sequential - many updates to same position)
        for (const auto& [i, st_ptr] : cv_entries)
        {
            const auto& st = *st_ptr;
            // M1 -> C
            auto newscore = st.score + param_->score_multi_paired(i, j);
            M1v_[j][i].update_max(newscore, TBType::M1_PAIRED);

            // M2 -> M1 C
            if (i-1>1 && !M1v_[i-1].empty())
            {
                auto M1_score = st.score + param_->score_multi_paired(i, j);
                auto it = M2v_[j].find(i);
                if (it==M2v_[j].end() || M1_score>it->second.score)
                {
                    for (const auto& [l, st_l]: M1v_[i-1])
                        M2v_[j][l].update_max(M1_score+st_l.score, TBType::M2_BIFURCATION, i-1);
                }
            }

            // F -> F C
            if (i>=1)
            {
                auto newscore_f = Fv_[i-1].score + st.score + param_->score_external_paired(i, j);
                Fv_[j].update_max(newscore_f, TBType::F_BIFURCATION, i-1);
            }
        }

        // Parallelize internal loop computation (most computationally intensive part)
        // Clear thread-local buffers
        for (auto& buf : tl_buffers) buf.clear();

#ifdef USE_OPENMP
        #pragma omp parallel if(cv_size >= PARALLEL_LOOP_THRESHOLD)
#endif
        {
#ifdef USE_OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            auto& local_buf = tl_buffers[tid];

#ifdef USE_OPENMP
            #pragma omp for schedule(dynamic)
#endif
            for (size_t idx = 0; idx < cv_size; ++idx)
            {
                const auto i = cv_entries[idx].first;
                const auto& st = *cv_entries[idx].second;

#ifdef HELIX_LENGTH
                // N -> ( ... C ... )
                if (i>1 && j<L)
                {
                    for (auto p=i-1; p>=1 && (i-1)-(p+1)+1<=opts.max_internal && allow_unpaired_range[p]>=i; --p)
                    {
                        auto q = next_pair[seq[p-1]].size()>0 ? next_pair[seq[p-1]][j] : 0;
                        while (q>0 && allow_unpaired_range[j]>=q && ((i-1)-(p+1)+1)+((q-1)-(j+1)+1)<=opts.max_internal)
                        {
                            if (opts.allow_paired(seq, p, q) && (i-p>1 || q-j>1))
                            {
                                auto newscore = st.score + param_->score_single_loop(p, q, i, j) + opts.additional_paired_score(p, q);
                                local_buf.Nv_updates.emplace_back(q, p, newscore, TBType::N_INTERNAL_LOOP,
                                    static_cast<u_int16_t>(i-p), static_cast<u_int16_t>(q-j));
                            }
                            q = next_pair[seq[p-1]][q];
                        }
                    }
                }
#else
                // C -> ( ... C ... )
                if (i>1 && j<L)
                {
                    for (auto p=i-1; p>=1 && (i-1)-(p+1)+1<=opts.max_internal && allow_unpaired_range[p]>=i; --p)
                    {
                        auto q = next_pair[seq[p-1]].size()>0 ? next_pair[seq[p-1]][j] : 0;
                        while (q>0 && allow_unpaired_range[j]>=q && ((i-1)-(p+1)+1)+((q-1)-(j+1)+1)<=opts.max_internal)
                        {
                            if (opts.allow_paired(seq, p, q))
                            {
                                auto newscore = st.score + param_->score_single_loop(p, q, i, j) + opts.additional_paired_score(p, q);
                                local_buf.Cv_updates.emplace_back(q, p, newscore, TBType::C_INTERNAL_LOOP,
                                    static_cast<u_int16_t>(i-p), static_cast<u_int16_t>(q-j));
                            }
                            q = next_pair[seq[p-1]][q];
                        }
                    }
                }
#endif
            }
        } // end parallel region

        // Merge thread-local buffers
        for (int t = 0; t < num_threads; ++t)
        {
#ifdef HELIX_LENGTH
            for (const auto& upd : tl_buffers[t].Nv_updates)
            {
                auto [p1, p2] = std::get<std::pair<u_int16_t, u_int16_t>>(upd.ptr);
                Nv_[upd.target_j][upd.key].update_max(upd.score, upd.manner, p1, p2);
            }
#else
            for (const auto& upd : tl_buffers[t].Cv_updates)
            {
                auto [p1, p2] = std::get<std::pair<u_int16_t, u_int16_t>>(upd.ptr);
                Cv_[upd.target_j][upd.key].update_max(upd.score, upd.manner, p1, p2);
            }
#endif
        }

        // M2: multi loop candidates without unpaired bases
        if (beam_size>0) beam_prune(M2v_[j], beam_size);
        {
            const size_t m2v_size = M2v_[j].size();
            std::vector<std::pair<u_int32_t, State const*>> m2v_entries;
            m2v_entries.reserve(m2v_size);
            for (const auto& [i, st] : M2v_[j])
                m2v_entries.emplace_back(i, &st);

            for (auto& buf : tl_buffers) buf.Mv_updates.clear();

#ifdef USE_OPENMP
            #pragma omp parallel if(m2v_size >= PARALLEL_LOOP_THRESHOLD)
#endif
            {
#ifdef USE_OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                auto& local_buf = tl_buffers[tid];

#ifdef USE_OPENMP
                #pragma omp for schedule(dynamic)
#endif
                for (size_t idx = 0; idx < m2v_size; ++idx)
                {
                    const auto i = m2v_entries[idx].first;
                    const auto& st = *m2v_entries[idx].second;

                    // M1 -> M2 - same position update
#ifdef USE_OPENMP
                    #pragma omp critical(update_M1v_j)
#endif
                    M1v_[j][i].update_max(st.score, TBType::M1_M2);

                    // M -> ... M2 ... - forward update
                    for (auto p=i-1; p>=1 && (i-1)-(p+1)+1<=opts.max_internal && allow_unpaired_range[p]>=i; --p)
                    {
                        auto q = next_pair[seq[p-1]].size()>0 ? next_pair[seq[p-1]][j] : 0;
                        if (q>0 && allow_unpaired_range[j]>=q && opts.allow_paired(seq, p, q))
                        {
                            auto newscore = param_->score_multi_unpaired(p+1, i-1) + param_->score_multi_unpaired(j+1, q-1) + st.score;
                            local_buf.Mv_updates.emplace_back(q, p, newscore, TBType::M_CLOSING,
                                static_cast<u_int16_t>(i-p), static_cast<u_int16_t>(q-j));
                        }
                    }
                }
            }

            // Merge Mv updates
            for (int t = 0; t < num_threads; ++t)
                for (const auto& upd : tl_buffers[t].Mv_updates)
                {
                    auto [p1, p2] = std::get<std::pair<u_int16_t, u_int16_t>>(upd.ptr);
                    Mv_[upd.target_j][upd.key].update_max(upd.score, upd.manner, p1, p2);
                }
        }

        // M1: right-most multi loop candidates
        if (beam_size>0) beam_prune(M1v_[j], beam_size);
        {
            const size_t m1v_size = M1v_[j].size();
            std::vector<std::pair<u_int32_t, State const*>> m1v_entries;
            m1v_entries.reserve(m1v_size);
            for (const auto& [i, st] : M1v_[j])
                m1v_entries.emplace_back(i, &st);

            for (auto& buf : tl_buffers) buf.M1v_updates.clear();

#ifdef USE_OPENMP
            #pragma omp parallel if(m1v_size >= PARALLEL_LOOP_THRESHOLD)
#endif
            {
#ifdef USE_OPENMP
                const int tid = omp_get_thread_num();
#else
                const int tid = 0;
#endif
                auto& local_buf = tl_buffers[tid];

#ifdef USE_OPENMP
                #pragma omp for schedule(static)
#endif
                for (size_t idx = 0; idx < m1v_size; ++idx)
                {
                    const auto i = m1v_entries[idx].first;
                    const auto& st = *m1v_entries[idx].second;

                    // M1 -> M1 . - forward update
                    if (j+1<=L && allow_unpaired_position[j+1])
                    {
                        auto newscore = st.score + param_->score_multi_unpaired(j+1, j+1);
                        local_buf.M1v_updates.emplace_back(j+1, i, newscore, TBType::M1_UNPAIRED, 0u);
                    }
                }
            }

            // Merge M1v updates
            for (int t = 0; t < num_threads; ++t)
                for (const auto& upd : tl_buffers[t].M1v_updates)
                    M1v_[upd.target_j][upd.key].update_max(upd.score, upd.manner, std::get<u_int32_t>(upd.ptr));
        }

        // F: external loops
        // F -> F .
        if (j+1<=L && allow_unpaired_position[j+1])
        {
            auto newscore = Fv_[j].score + param_->score_external_unpaired(j+1, j+1);
            Fv_[j+1].update_max(newscore, TBType::F_UNPAIRED);
        }
    }

    // std::cout << omp_get_wtime()-wtime << std::endl;
    return Fv_[L].score;
}

template < typename P, typename S >
auto
LinFold<P, S>::
traceback_viterbi() -> std::vector<u_int32_t>
{
    const auto L = Fv_.size()-1;
    std::vector<u_int32_t> pair(L+1, 0);
    std::queue<std::tuple<State, u_int32_t, u_int32_t>> tb_queue;
    tb_queue.emplace(Fv_[L], 1, L);

    while (!tb_queue.empty())
    {
        const auto [st, i, j] = tb_queue.front();
        tb_queue.pop();

        switch (st.manner)
        {
            case TBType::H_CLOSING:
                break;
#ifdef HELIX_LENGTH
            case TBType::N_HAIRPIN_LOOP: {
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                pair[i] = j;
                pair[j] = i;
                break;
            }
            case TBType::N_INTERNAL_LOOP: {
                const auto [p, q] = std::get<1>(st.ptr);
                const auto k = i+p;
                const auto l = j-q;
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                assert(k < l);
                tb_queue.emplace(Cv_[l][k], k, l);
                pair[i] = j;
                pair[j] = i;
                break;
            }
            case TBType::N_MULTI_LOOP: {
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                tb_queue.emplace(Mv_[j][i], i, j);
                pair[i] = j;
                pair[j] = i;
                break;
            }
            case TBType::E_HELIX: {
                tb_queue.emplace(Ev_[j-1][i+1], i+1, j-1);
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                pair[i] = j;
                pair[j] = i;
                break;
            }
            case TBType::E_TERMINAL: {
                tb_queue.emplace(Nv_[j][i], i, j);
                break;
            }
            case TBType::C_TERMINAL: {
                tb_queue.emplace(Nv_[j][i], i, j);
                break;
            }
            case TBType::C_HELIX: {
                const auto m = std::get<0>(st.ptr);
                tb_queue.emplace(Nv_[j-(m-1)][i+(m-1)], i+(m-1), j-(m-1));
                for (auto k=2; k<=m; k++)
                {
                    assert(pair[i+(k-2)] == 0);
                    assert(pair[j-(k-2)] == 0);
                    pair[i+(k-2)] = j-(k-2);
                    pair[j-(k-2)] = i+(k-2);
                }
                break;
            }
            case TBType::C_HELIX_E: {
                const auto m = std::get<0>(st.ptr);
                tb_queue.emplace(Ev_[j-(m-1)][i+(m-1)], i+(m-1), j-(m-1));
                for (auto k=2; k<m; k++)
                {
                    assert(pair[i+(k-2)] == 0);
                    assert(pair[j-(k-2)] == 0);
                    pair[i+(k-2)] = j-(k-2);
                    pair[j-(k-2)] = i+(k-2);
                }
                break;
            }
#else
            case TBType::C_HAIRPIN_LOOP: {
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                pair[i] = j;
                pair[j] = i;
                break;
            }
            case TBType::C_INTERNAL_LOOP: {
                const auto [p, q] = std::get<1>(st.ptr);
                const auto k = i+p;
                const auto l = j-q;
                tb_queue.emplace(Cv_[l][k], k, l);
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                pair[i] = j;
                pair[j] = i;
                break;
            }
            case TBType::C_MULTI_LOOP: {
                tb_queue.emplace(Mv_[j][i], i, j);
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                pair[i] = j;
                pair[j] = i;
                break;
            }
#endif
            case TBType::M_CLOSING: {
                const auto [p, q] = std::get<1>(st.ptr);
                const auto k = i+p;
                const auto l = j-q;
                tb_queue.emplace(M2v_[l][k], k, l);
                break;
            }
            case TBType::M2_BIFURCATION: {
                const auto k = std::get<0>(st.ptr);
                tb_queue.emplace(M1v_[k][i], i, k);
                tb_queue.emplace(Cv_[j][k+1], k+1, j);
                break;
            }
            case TBType::M1_M2: {
                tb_queue.emplace(M2v_[j][i], i, j);
                break;
            }            
            case TBType::M1_PAIRED: {
                tb_queue.emplace(Cv_[j][i], i, j);
                break;
            }
            case TBType::M1_UNPAIRED: {
                tb_queue.emplace(M1v_[j-1][i], i, j-1);
                break;
            }
            case TBType::NONE:
            case TBType::F_START: {
                break;
            }
            case TBType::F_UNPAIRED: {
                tb_queue.emplace(Fv_[j-1], i, j-1);
                break;
            }
            case TBType::F_BIFURCATION: {
                const auto k = std::get<0>(st.ptr);
                tb_queue.emplace(Fv_[k], 1, k);
                tb_queue.emplace(Cv_[j][k+1], k+1, j);
                break;
            }
        }
    }

    return pair;
}

template < typename P, typename S >
auto
LinFold<P, S>::
traceback_viterbi(const std::string& seq, const Options& opts) -> std::pair<typename P::ScoreType, std::vector<u_int32_t>>
{
    const auto L = Fv_.size()-1;
    std::vector<u_int32_t> pair(L+1, 0);
    std::queue<std::tuple<State, u_int32_t, u_int32_t>> tb_queue;
    tb_queue.emplace(Fv_[L], 1, L);
    ScoreType e = 0.;

    while (!tb_queue.empty())
    {
        const auto [st, i, j] = tb_queue.front();
        tb_queue.pop();

        switch (st.manner)
        {
            case TBType::H_CLOSING: 
                break;
#ifdef HELIX_LENGTH
            case TBType::N_HAIRPIN_LOOP: {
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                e += param_->score_hairpin(i, j) + opts.additional_paired_score(i, j);
                param_->count_hairpin(i, j, 1.);
                pair[i] = j;
                pair[j] = i;
                break;
            }
            case TBType::N_INTERNAL_LOOP: {
                const auto [p, q] = std::get<1>(st.ptr);
                const auto k = i+p;
                const auto l = j-q;
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                assert(k < l);
                e += param_->score_single_loop(i, j, k, l) + opts.additional_paired_score(i, j);
                param_->count_single_loop(i, j, k, l, 1.);
                tb_queue.emplace(Cv_[l][k], k, l);
                pair[i] = j;
                pair[j] = i;
                break;
            }
            case TBType::N_MULTI_LOOP: {
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                e += param_->score_multi_loop(i, j) + opts.additional_paired_score(i, j);
                param_->count_multi_loop(i, j, 1.);
                tb_queue.emplace(Mv_[j][i], i, j);
                pair[i] = j;
                pair[j] = i;
                break;
            }
            case TBType::E_HELIX: {
                tb_queue.emplace(Ev_[j-1][i+1], i+1, j-1);
                e += param_->score_single_loop(i, j, i+1, j-1) + opts.additional_paired_score(i, j);
                param_->count_single_loop(i, j, i+1, j-1, 1.);
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                pair[i] = j;
                pair[j] = i;
                break;
            }
            case TBType::E_TERMINAL: {
                tb_queue.emplace(Nv_[j][i], i, j);
                break;
            }
            case TBType::C_TERMINAL: {
                tb_queue.emplace(Nv_[j][i], i, j);
                e += param_->score_helix(i, j, 1);
                param_->count_helix(i, j, 1, 1.);
                break;
            }
            case TBType::C_HELIX: {
                const auto m = std::get<0>(st.ptr);
                tb_queue.emplace(Nv_[j-(m-1)][i+(m-1)], i+(m-1), j-(m-1));
                ScoreType lp = 0.;
                for (auto k=2; k<=m; k++)
                {
                    assert(pair[i+(k-2)] == 0);
                    assert(pair[j-(k-2)] == 0);
                    pair[i+(k-2)] = j-(k-2);
                    pair[j-(k-2)] = i+(k-2);
                    lp += opts.additional_paired_score(i+(k-2), j-(k-2));
                }
                e += param_->score_helix(i, j, m) + lp;
                param_->count_helix(i, j, m, 1.);
                break;
            }
            case TBType::C_HELIX_E: {
                const auto m = std::get<0>(st.ptr);
                tb_queue.emplace(Ev_[j-(m-1)][i+(m-1)], i+(m-1), j-(m-1));
                ScoreType lp = 0.;
                for (auto k=2; k<m; k++)
                {
                    assert(pair[i+(k-2)] == 0);
                    assert(pair[j-(k-2)] == 0);
                    pair[i+(k-2)] = j-(k-2);
                    pair[j-(k-2)] = i+(k-2);
                    lp += opts.additional_paired_score(i+(k-2), j-(k-2));
                }
                e += param_->score_helix(i, j, m) + lp;
                param_->count_helix(i, j, m, 1.);
                break;
            }
#else
            case TBType::C_HAIRPIN_LOOP: {
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                e += param_->score_hairpin(i, j) + opts.additional_paired_score(i, j);
                param_->count_hairpin(i, j, 1.);
                pair[i] = j;
                pair[j] = i;
                break;
            }
            case TBType::C_INTERNAL_LOOP: {
                const auto [p, q] = std::get<1>(st.ptr);
                const auto k = i+p;
                const auto l = j-q;
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                assert(k < l);
                e += param_->score_single_loop(i, j, k, l) + opts.additional_paired_score(i, j);
                param_->count_single_loop(i, j, k, l, 1.);
                tb_queue.emplace(Cv_[l][k], k, l);
                pair[i] = j;
                pair[j] = i;
                break;
            }
            case TBType::C_MULTI_LOOP: {
                assert(pair[i] == 0);
                assert(pair[j] == 0);
                e += param_->score_multi_loop(i, j) + opts.additional_paired_score(i, j);
                param_->count_multi_loop(i, j, 1.);
                tb_queue.emplace(Mv_[j][i], i, j);
                pair[i] = j;
                pair[j] = i;
                break;
            }
#endif
            case TBType::M_CLOSING: {
                const auto [p, q] = std::get<1>(st.ptr);
                const auto k = i+p;
                const auto l = j-q;
                e += param_->score_multi_unpaired(i+1, k-1) + param_->score_multi_unpaired(l+1, j-1);
                param_->count_multi_unpaired(i+1, k-1, 1.); 
                param_->count_multi_unpaired(l+1, j-1, 1.);
                tb_queue.emplace(M2v_[l][k], k, l);
                break;
            }
            case TBType::M2_BIFURCATION: {
                const auto k = std::get<0>(st.ptr);
                tb_queue.emplace(M1v_[k][i], i, k);
                e += param_->score_multi_paired(k+1, j);
                param_->count_multi_paired(k+1, j, 1.);
                tb_queue.emplace(Cv_[j][k+1], k+1, j);
                break;
            }
            case TBType::M1_M2: {
                tb_queue.emplace(M2v_[j][i], i, j);
                break;
            }            
            case TBType::M1_PAIRED: {
                e += param_->score_multi_paired(i, j);
                param_->count_multi_paired(i, j, 1.);
                tb_queue.emplace(Cv_[j][i], i, j);
                break;
            }
            case TBType::M1_UNPAIRED: {
                e += param_->score_multi_unpaired(j, j);
                param_->count_multi_unpaired(j, j, 1.);
                tb_queue.emplace(M1v_[j-1][i], i, j-1);
                break;
            }
            case TBType::NONE:
                break;
            case TBType::F_START: {
                e += param_->score_external_zero();
                param_->count_external_zero(1.);
                break;
            }
            case TBType::F_UNPAIRED: {
                e += param_->score_external_unpaired(j, j);
                param_->count_external_unpaired(j, j, 1.);
                tb_queue.emplace(Fv_[j-1], i, j-1);
                break;
            }
            case TBType::F_BIFURCATION: {
                const auto k = std::get<0>(st.ptr);
                e += param_->score_external_paired(k+1, j);
                param_->count_external_paired(k+1, j, 1.);
                tb_queue.emplace(Fv_[k], 1, k);
                tb_queue.emplace(Cv_[j][k+1], k+1, j);
                break;
            }
        }
    }

    return std::make_pair(e, pair);
}

template <typename S>
auto
logsumexp(S x, S y)
{
    return x>y ? log1p(exp(y-x))+x : log1p(exp(x-y))+y;
}

template < typename P, typename S >
auto
LinFold<P, S>::
beam_prune(std::unordered_map<u_int32_t, AlphaBeta>& states, u_int32_t beam_size) -> ScoreType
{
    static const ScoreType NEG_INF2 = std::numeric_limits<ScoreType>::lowest()/1e10;
    if (states.size() <= beam_size) return NEG_INF2;

    std::vector<std::pair<ScoreType, u_int32_t>> v;
    for (const auto& [i, st] : states)
    {
        auto k = i-1;
        ScoreType newscore = std::numeric_limits<ScoreType>::lowest();
        if (k==0)
            newscore = st.alpha;
        else if (Fio_[k].alpha > NEG_INF2)
            newscore = Fio_[k].alpha + st.alpha;
        v.emplace_back(newscore, i); 
    }

    // Select the top beam in expected O(candidate count), without sorting
    // all queued candidates when many positions share the next partner.
    auto cutoff = std::begin(v) + beam_size - 1;
    std::nth_element(std::begin(v), cutoff, std::end(v), [](const auto& x, const auto& y) {
        return x.first != y.first ? x.first > y.first : x.second < y.second;
    });
    auto th = cutoff->first;
    for (size_t rank = beam_size; rank < v.size(); ++rank)
        states.erase(v[rank].second);
    if (states.bucket_count() > 2 * static_cast<size_t>(beam_size))
        states.rehash(beam_size);

    return th;
}

template < typename P, typename S >
auto 
LinFold<P, S>::
compute_inside(const std::string& seq, const Options& opts) -> ScoreType
{
    // auto wtime = omp_get_wtime();
    const auto beam_size = opts.beam_size();
    const auto L = seq.size();
    const ScoreType NEG_INF = std::numeric_limits<ScoreType>::lowest();
    Hio_.clear();  Hio_.resize(L+1);
    Cio_.clear();  Cio_.resize(L+1);
    Mio_.clear();  Mio_.resize(L+1);
    M1io_.clear(); M1io_.resize(L+1);
    M2io_.clear(); M2io_.resize(L+1);
    Fio_.clear();  Fio_.resize(L+1);
#ifdef HELIX_LENGTH
    Nio_.clear();  Nio_.resize(L+1);
    Eio_.clear();  Eio_.resize(L+1);
#endif

    const auto [next_pair, allow_unpaired_range, allow_unpaired_position] = opts.make_constraint(seq /*, "acgu"s */);

    Fio_[0].alpha = logsumexp(Fio_[0].alpha, param_->score_external_zero());
    for (u_int32_t j=1; j<=2 && j<=L && allow_unpaired_position[j]; ++j)
        Fio_[j].alpha = logsumexp(Fio_[j].alpha, param_->score_external_unpaired(1, j));

    for (auto j=1; j<=L; j++)
    {
        if (opts.stru.size()==0 || opts.stru[j]!=Options::UNPAIRED && opts.stru[j]!=Options::PAIRED_R)
        {
            // find a smallest hairpin loop candidate H(j, k)
            auto k = next_pair[seq[j-1]].size()>0 ? next_pair[seq[j-1]][j] : 0; // nearest k paired with j
            while (k>0 && k-j<=opts.min_hairpin)
                k = next_pair[seq[j-1]][k];
            if (opts.stru.size()>0 && opts.stru[j]<=L && opts.stru[j]>j) k=opts.stru[j]; // use direct base-pair constraint

            if (k>0 && allow_unpaired_range[j]>=k && opts.allow_paired(seq, j, k))
                Hio_[k][j].alpha = logsumexp(Hio_[k][j].alpha, param_->score_hairpin(j, k)); // TBType::H_CLOSING
        }

        // H: hairpin loops
        if (beam_size > 0) beam_prune(Hio_[j], beam_size);
        for (const auto& [i, st]: Hio_[j])
        {
#ifdef HELIX_LENGTH
            // N -> ( ... )
            auto newscore = st.alpha + opts.additional_paired_score(i, j);
            Nio_[j][i].alpha = logsumexp(Nio_[j][i].alpha, newscore); // TBType::N_HAIRPIN_LOOP
#else
            // C -> ( ... )
            auto newscore = st.alpha + opts.additional_paired_score(i, j);
            Cio_[j][i].alpha = logsumexp(Cio_[j][i].alpha, newscore); // TBType::C_HAIRPIN_LOOP
#endif

            // extend H(i, j) to H(i, k)
            auto k = next_pair[seq[i-1]].size()>0 ? next_pair[seq[i-1]][j] : 0;
            if (k>0 && allow_unpaired_range[i]>=k && opts.allow_paired(seq, i, k))
                Hio_[k][i].alpha = logsumexp(Hio_[k][i].alpha, param_->score_hairpin(i, k)); // TBType::H_CLOSING

        }
        if (j==1) continue; // TODO: really need this line?

        // M: multi loop candidates
        if (beam_size > 0) beam_prune(Mio_[j], beam_size);
        for (const auto& [i, st]: Mio_[j])
        {
#ifdef HELIX_LENGTH
            // N -> ( M )
            auto newscore = st.alpha + param_->score_multi_loop(i, j) + opts.additional_paired_score(i, j);
            Nio_[j][i].alpha = logsumexp(Nio_[j][i].alpha, newscore); // TBType::N_MULTI_LOOP
#else
            // C -> ( M )
            auto newscore = st.alpha + param_->score_multi_loop(i, j) + opts.additional_paired_score(i, j);
            Cio_[j][i].alpha = logsumexp(Cio_[j][i].alpha, newscore); // TBType::C_MULTI_LOOP
#endif

            // extend M(i, j) to M(i, k)
            auto k = next_pair[seq[i-1]].size()>0 ? next_pair[seq[i-1]][j] : 0;
            // auto [l1, l2] = std::get<1>(st.ptr);
            if (k>0 && allow_unpaired_range[j]>=k && opts.allow_paired(seq, i, k))
            {
                auto newscore = st.alpha + param_->score_multi_unpaired(j+1, k-1);
                Mio_[k][i].alpha = logsumexp(Mio_[k][i].alpha, newscore); // TBType::M_CLOSING
            }
        }

#ifdef HELIX_LENGTH
        // N: isolated closed loops
        if (beam_size > 0) beam_prune(Nio_[j], beam_size);
        for (const auto& [i, st]: Nio_[j])
        {
            // E -> N ; terminal of extended helix
            Eio_[j][i].alpha = logsumexp(Eio_[j][i].alpha, st.alpha); // TBType::E_TERMINAL

            if (opts.max_helix > 0)
            {
                // C -> N ; isolated base-pair
                Cio_[j][i].alpha = logsumexp(Cio_[j][i].alpha, st.alpha+param_->score_helix(i, j, 1)); // TBType::C_TERMINAL

                // C -> ((( N ))) ; helix (< max_helix_length)
                ScoreType lp = ScoreType(0.);
                for (auto m=2; m<=opts.max_helix; m++)
                {
                    if (i-(m-1)<1 || j+(m-1)>L || !opts.allow_paired(seq, i-(m-1), j+(m-1))) break;
                    lp += opts.additional_paired_score(i-(m-1), j+(m-1));
                    auto newscore = st.alpha + param_->score_helix(i-(m-1), j+(m-1), m) + lp;
                    Cio_[j+(m-1)][i-(m-1)].alpha = logsumexp(Cio_[j+(m-1)][i-(m-1)].alpha, newscore); // TBType::C_HELIX
                }
            }
        }

        // E: extended helices
        if (beam_size > 0) beam_prune(Eio_[j], beam_size);
        for (const auto& [i, st]: Eio_[j])
        {
            // E -> ( E ) ; extended helix longer than max_helix_length
            if (i-1>=1 && j+1<=L && opts.allow_paired(seq, i-1, j+1))
            {
                auto newscore = st.alpha + param_->score_single_loop(i-1, j+1, i, j) + opts.additional_paired_score(i-1, j+1);
                Eio_[j+1][i-1].alpha = logsumexp(Eio_[j+1][i-1].alpha, newscore); // TBType::E_HELIX
            }

            if (opts.max_helix > 0)
            {
                // C -> ((( E ))) ; helix (= max_helix_length)
                ScoreType lp = ScoreType(0.);
                u_int32_t m;
                for (m=2; m<=opts.max_helix; m++)
                {
                    if (i-(m-1)<1 || j+(m-1)>L || !opts.allow_paired(seq, i-(m-1), j+(m-1))) break;
                    lp += opts.additional_paired_score(i-(m-1), j+(m-1));
                }
                if (m>opts.max_helix && i-(m-1)>=1 && j+(m-1)<=L && opts.allow_paired(seq, i-(m-1), j+(m-1)))
                {
                    lp += opts.additional_paired_score(i-(m-1), j+(m-1));
                    auto newscore = st.alpha + param_->score_helix(i-(m-1), j+(m-1), m) + lp;
                    Cio_[j+(m-1)][i-(m-1)].alpha = logsumexp(Cio_[j+(m-1)][i-(m-1)].alpha, newscore); // TBType::C_HELIX_E
                }
            }
            else
            {
                Cio_[j][i].alpha = logsumexp(Cio_[j][i].alpha, st.alpha); // TBType::C_HELIX_E
            }
        }
#endif

        // C: closed loops
        if (beam_size > 0) beam_prune(Cio_[j], beam_size);
        for (const auto& [i, st]: Cio_[j])
        {
            // M1 -> C
            auto newscore = st.alpha + param_->score_multi_paired(i, j);
            M1io_[j][i].alpha = logsumexp(M1io_[j][i].alpha, newscore); // TBType::M1_PAIRED

            // M2 -> M1 C
            if (i-1>1 && !M1io_[i-1].empty()) 
            {
                auto M1_score = st.alpha + param_->score_multi_paired(i, j); // C -> M1
                for (const auto& [l, st_l]: M1io_[i-1])
                    M2io_[j][l].alpha = logsumexp(M2io_[j][l].alpha, M1_score+st_l.alpha); // TBType::M2_BIFURCATION
            }
            
            // F -> F C
            if (i>=1)
            {
                auto newscore = Fio_[i-1].alpha + st.alpha + param_->score_external_paired(i, j);
                Fio_[j].alpha = logsumexp(Fio_[j].alpha, newscore); // TBType::F_BIFURCATION;
            }

#ifdef HELIX_LENGTH
            // N -> ( ... C ... )
            if (i>1 && j<L)
            {
                for (auto p=i-1; p>=1 && (i-1)-(p+1)+1<=opts.max_internal && allow_unpaired_range[p]>=i; --p) 
                {
                    auto q = next_pair[seq[p-1]].size()>0 ? next_pair[seq[p-1]][j] : 0;
                    while (q>0 && allow_unpaired_range[j]>=q && ((i-1)-(p+1)+1)+((q-1)-(j+1)+1)<=opts.max_internal)
                    {
                        if (opts.allow_paired(seq, p, q) && (i-p>1 || q-j>1))
                        {
                            auto newscore = st.alpha + param_->score_single_loop(p, q, i, j) + opts.additional_paired_score(p, q);
                            Nio_[q][p].alpha = logsumexp(Nio_[q][p].alpha, newscore); // TBType::N_INTERNAL_LOOP
                        }
                        q = next_pair[seq[p-1]][q];
                    }
                }
            }
#else
            // C -> ( ... C ... )
            if (i>1 && j<L)
            {
                for (auto p=i-1; p>=1 && (i-1)-(p+1)+1<=opts.max_internal && allow_unpaired_range[p]>=i; --p) 
                {
                    auto q = next_pair[seq[p-1]].size()>0 ? next_pair[seq[p-1]][j] : 0;
                    while (q>0 && allow_unpaired_range[j]>=q && ((i-1)-(p+1)+1)+((q-1)-(j+1)+1)<=opts.max_internal)
                    {
                        if (opts.allow_paired(seq, p, q))
                        {
                            auto newscore = st.alpha + param_->score_single_loop(p, q, i, j) + opts.additional_paired_score(p, q);
                            Cio_[q][p].alpha = logsumexp(Cio_[q][p].alpha, newscore); // TBType::C_INTERNAL_LOOP
                        }
                        q = next_pair[seq[p-1]][q];
                    }
                }
            }
#endif
        }

        // M2: multi loop candidates without unpaired bases
        if (beam_size>0) beam_prune(M2io_[j], beam_size);
        for (const auto& [i, st]: M2io_[j])
        {
            // M1 -> M2
            M1io_[j][i].alpha = logsumexp(M1io_[j][i].alpha, st.alpha); // TBType::M1_M2

            // M -> ... M2 ...
            for (auto p=i-1; p>=1 && (i-1)-(p+1)+1<=opts.max_internal && allow_unpaired_range[p]>=i; --p) // TODO: is opts.max_internal OK?
            {
                auto q = next_pair[seq[p-1]].size()>0 ? next_pair[seq[p-1]][j] : 0;
                if (q>0 && allow_unpaired_range[j]>=q && opts.allow_paired(seq, p, q) /*&& ((i-1)-(p+1)+1)+((q-1)-(j+1)+1)<=opts.max_internal*/)
                {
                    auto newscore = param_->score_multi_unpaired(p+1, i-1) + param_->score_multi_unpaired(j+1, q-1) + st.alpha;
                    Mio_[q][p].alpha = logsumexp(Mio_[q][p].alpha, newscore); // TBType::M_CLOSING
                }
            }
        }

        // M1: right-most multi loop candidates
        if (beam_size>0) beam_prune(M1io_[j], beam_size);
        for (const auto& [i, st]: M1io_[j])
        {
            // M1 -> M1 .
            if (j+1<=L && allow_unpaired_position[j+1])
            {
                auto newscore = st.alpha + param_->score_multi_unpaired(j+1, j+1);
                M1io_[j+1][i].alpha = logsumexp(M1io_[j+1][i].alpha, newscore); // TBType::M1_UNPAIRED
            }
        }

        // F: external loops
        // F -> F .
        if (j+1<=L && allow_unpaired_position[j+1])
        {
            auto newscore = Fio_[j].alpha + param_->score_external_unpaired(j+1, j+1);
            Fio_[j+1].alpha = logsumexp(Fio_[j+1].alpha, newscore); // TBType::F_UNPAIRED
        }
    }

    // std::cout << omp_get_wtime()-wtime << std::endl;
    return Fio_[L].alpha;
}

template < typename P, typename S >
void 
LinFold<P, S>::
compute_outside(const std::string& seq, const Options& opts)
{
    const auto L = seq.size();
    const ScoreType NEG_INF = std::numeric_limits<ScoreType>::lowest();

    const auto [next_pair, allow_unpaired_range, allow_unpaired_position] = opts.make_constraint(seq /*, "acgu"s */); // TODO: reuse these values from inside computation

    Fio_[L].beta = ScoreType(0.);

    for (auto j=L; j>1; j--)
    {
        // F: external loops
        // F -> F .
        if (j+1<=L && allow_unpaired_position[j+1])
        {
            auto newscore = param_->score_external_unpaired(j+1, j+1);
            Fio_[j].beta = logsumexp(Fio_[j].beta, Fio_[j+1].beta + newscore); // TBType::F_UNPAIRED
        }

        // M1: right-most multi loop candidates
        for (auto& [i, st]: M1io_[j])
        {
            // M1 -> M1 .
            if (j+1<=L && allow_unpaired_position[j+1])
            {
                auto newscore = param_->score_multi_unpaired(j+1, j+1);
                st.beta = logsumexp(st.beta, beta_or_pruned(M1io_[j+1], i) + newscore); // TBType::M1_UNPAIRED
            }
        }

        // M2: multi loop candidates without unpaired bases
        for (auto& [i, st]: M2io_[j])
        {
            // M1 -> M2
            st.beta = logsumexp(st.beta, beta_or_pruned(M1io_[j], i)); // TBType::M1_M2

            // M -> ... M2 ...
            for (auto p=i-1; p>=1 && (i-1)-(p+1)+1<=opts.max_internal && allow_unpaired_range[p]>=i; --p) // TODO: is opts.max_internal OK?
            {
                auto q = next_pair[seq[p-1]].size()>0 ? next_pair[seq[p-1]][j] : 0;
                if (q>0 && allow_unpaired_range[j]>=q && opts.allow_paired(seq, p, q) /*&& ((i-1)-(p+1)+1)+((q-1)-(j+1)+1)<=opts.max_internal*/)
                {
                    auto newscore = param_->score_multi_unpaired(p+1, i-1) + param_->score_multi_unpaired(j+1, q-1);
                    st.beta = logsumexp(st.beta, beta_or_pruned(Mio_[q], p) + newscore); // TBType::M_CLOSING
                }
            }
        }

        // C: closed loops
        for (auto& [i, st]: Cio_[j])
        {
            // M1 -> C
            auto newscore = param_->score_multi_paired(i, j);
            st.beta = logsumexp(st.beta, beta_or_pruned(M1io_[j], i) + newscore); // TBType::M1_PAIRED

            // M2 -> M1 C
            if (i-1>1 && !M1io_[i-1].empty()) 
            {
                auto M1_score = param_->score_multi_paired(i, j); // C -> M1
                for (auto& [l, st_l]: M1io_[i-1])
                {
                    const auto beta = beta_or_pruned(M2io_[j], l);
                    st.beta = logsumexp(st.beta, beta + M1_score + st_l.alpha); // TBType::M2_BIFURCATION
                    st_l.beta = logsumexp(st_l.beta, beta + M1_score + st.alpha);
                }
            }
            
            // F -> F C
            if (i>=1)
            {
                auto newscore = param_->score_external_paired(i, j);
                Fio_[i-1].beta = logsumexp(Fio_[i-1].beta, Fio_[j].beta + st.alpha + newscore); // TBType::F_BIFURCATION
                st.beta = logsumexp(st.beta, Fio_[j].beta + Fio_[i-1].alpha + newscore); // TBType::F_BIFURCATION
            }

#ifdef HELIX_LENGTH
            // N -> ( ... C ... )
            if (i>1 && j<L)
            {
                for (auto p=i-1; p>=1 && (i-1)-(p+1)+1<=opts.max_internal && allow_unpaired_range[p]>=i; --p) 
                {
                    auto q = next_pair[seq[p-1]].size()>0 ? next_pair[seq[p-1]][j] : 0;
                    while (q>0 && allow_unpaired_range[j]>=q && ((i-1)-(p+1)+1)+((q-1)-(j+1)+1)<=opts.max_internal)
                    {
                        if (opts.allow_paired(seq, p, q) && (i-p>1 || q-j>1))
                        {
                            auto newscore = param_->score_single_loop(p, q, i, j) + opts.additional_paired_score(p, q);
                            st.beta = logsumexp(st.beta, beta_or_pruned(Nio_[q], p) + newscore); // TBType::N_INTERNAL_LOOP
                        }
                        q = next_pair[seq[p-1]][q];
                    }
                }
            }
#else
            // C -> ( ... C ... )
            if (i>1 && j<L)
            {
                for (auto p=i-1; p>=1 && (i-1)-(p+1)+1<=opts.max_internal && allow_unpaired_range[p]>=i; --p) 
                {
                    auto q = next_pair[seq[p-1]].size()>0 ? next_pair[seq[p-1]][j] : 0;
                    while (q>0 && allow_unpaired_range[j]>=q && ((i-1)-(p+1)+1)+((q-1)-(j+1)+1)<=opts.max_internal)
                    {
                        if (opts.allow_paired(seq, p, q))
                        {
                            auto newscore = param_->score_single_loop(p, q, i, j) + opts.additional_paired_score(p, q);
                            st.beta = logsumexp(st.beta, beta_or_pruned(Cio_[q], p) + newscore); // TBType::C_INTERNAL_LOOP
                        }
                        q = next_pair[seq[p-1]][q];
                    }
                }
            }
#endif
        }

#ifdef HELIX_LENGTH
        // E: extended helices
        for (auto& [i, st]: Eio_[j])
        {
            // E -> ( E ) ; extended helix longer than max_helix_length
            if (i-1>=1 && j+1<=L && opts.allow_paired(seq, i-1, j+1))
            {
                auto newscore = param_->score_single_loop(i-1, j+1, i, j) + opts.additional_paired_score(i-1, j+1);
                st.beta = logsumexp(st.beta, beta_or_pruned(Eio_[j+1], i-1) + newscore); // TBType::E_HELIX
            }

            if (opts.max_helix > 0)
            {
                // C -> ((( E ))) ; helix (= max_helix_length)
                ScoreType lp = ScoreType(0.);
                u_int32_t m;
                for (m=2; m<=opts.max_helix; m++)
                {
                    if (i-(m-1)<1 || j+(m-1)>L || !opts.allow_paired(seq, i-(m-1), j+(m-1))) break;
                    lp += opts.additional_paired_score(i-(m-1), j+(m-1));
                }
                if (m>opts.max_helix && i-(m-1)>=1 && j+(m-1)<=L && opts.allow_paired(seq, i-(m-1), j+(m-1)))
                {
                    lp += opts.additional_paired_score(i-(m-1), j+(m-1));
                    auto newscore = param_->score_helix(i-(m-1), j+(m-1), m) + lp;
                    st.beta = logsumexp(st.beta, beta_or_pruned(Cio_[j+(m-1)], i-(m-1)) + newscore); // TBType::C_HELIX_E
                }
            }
            else
            {
                st.beta = logsumexp(st.beta, beta_or_pruned(Cio_[j], i)); // TBType::C_HELIX_E
            }
        }

        // N: isolated closed loops
        for (auto& [i, st]: Nio_[j])
        {
            // E -> N ; terminal of extended helix
            st.beta = logsumexp(st.beta, beta_or_pruned(Eio_[j], i)); // TBType::E_TERMINAL

            if (opts.max_helix > 0)
            {
                // C -> N ; isolated base-pair
                st.beta = logsumexp(st.beta, beta_or_pruned(Cio_[j], i) + param_->score_helix(i, j, 1)); // TBType::C_TERMINAL

                // C -> ((( N ))) ; helix (< max_helix_length)
                ScoreType lp = ScoreType(0.);
                for (auto m=2; m<=opts.max_helix; m++)
                {
                    if (i-(m-1)<1 || j+(m-1)>L || !opts.allow_paired(seq, i-(m-1), j+(m-1))) break;
                    lp += opts.additional_paired_score(i-(m-1), j+(m-1));
                    auto newscore = param_->score_helix(i-(m-1), j+(m-1), m) + lp;
                    st.beta = logsumexp(st.beta, beta_or_pruned(Cio_[j+(m-1)], i-(m-1)) + newscore); // TBType::C_HELIX
                }
            }
        }
#endif
        // M: multi loop candidates
        for (auto& [i, st]: Mio_[j])
        {
#ifdef HELIX_LENGTH
            // N -> ( M )
            auto newscore = param_->score_multi_loop(i, j) + opts.additional_paired_score(i, j);
            st.beta = logsumexp(st.beta, beta_or_pruned(Nio_[j], i) + newscore); // TBType::N_MULTI_LOOP
#else
            // C -> ( M )
            auto newscore = param_->score_multi_loop(i, j) + opts.additional_paired_score(i, j);
            st.beta = logsumexp(st.beta, beta_or_pruned(Cio_[j], i) + newscore); // TBType::C_MULTI_LOOP
#endif

            // extend M(i, j) to M(i, k)
            auto k = next_pair[seq[i-1]].size()>0 ? next_pair[seq[i-1]][j] : 0;
            // auto [l1, l2] = std::get<1>(st.ptr);
            if (k>0 && allow_unpaired_range[j]>=k && opts.allow_paired(seq, i, k))
            {
                auto newscore = param_->score_multi_unpaired(j+1, k-1);
                st.beta = logsumexp(st.beta, beta_or_pruned(Mio_[k], i) + newscore); // TBType::M_CLOSING
            }
        }
    }
}

template < typename P, typename S >
auto 
LinFold<P, S>::
compute_basepairing_probabilities(const std::string& seq, const Options& opts) const
    -> std::vector<std::vector<std::pair<u_int32_t, float>>>
{
    const auto L = seq.size();
    const ScoreType NEG_INF = std::numeric_limits<ScoreType>::lowest();
    const auto log_partition_coefficient = Fio_[L].alpha;
    std::vector<std::vector<std::pair<u_int32_t, float>>> result(L+1);
    // No complete structure survived the constraints and beam. Subtracting
    // two NEG_INF sentinels would yield zero and a false probability of one.
    if (log_partition_coefficient == NEG_INF)
        return result;

    std::vector<std::unordered_map<u_int32_t, float>> by_right(L+1);
    // Do not create entries for unreachable transitions. Apply the export
    // cutoff only to the sum, since many small contributions can add up.
    auto add_probability = [&](u_int32_t i, u_int32_t j, auto contribution) {
        if (contribution > 0)
            by_right[j][i] += contribution;
    };

    const auto [next_pair, allow_unpaired_range, allow_unpaired_position] = opts.make_constraint(seq /*, "acgu"s */); // TODO: reuse these values from inside computation

    for (auto j=1; j<=L; j++)
    {
        // H: hairpin loops
        for (const auto& [i, st]: Hio_[j])
        {
#ifdef HELIX_LENGTH
            // N -> ( ... )
            auto newscore = st.alpha + opts.additional_paired_score(i, j);
            const auto beta = beta_or_pruned(Nio_[j], i);
            add_probability(i, j, exp(newscore + beta - log_partition_coefficient)); // TBType::N_HAIRPIN_LOOP
#else
            // C -> ( ... )
            auto newscore = st.alpha + opts.additional_paired_score(i, j);
            add_probability(i, j, exp(newscore + beta_or_pruned(Cio_[j], i) - log_partition_coefficient)); // TBType::C_HAIRPIN_LOOP
#endif
        }
        if (j==1) continue; // TODO: really need this line?

        // M: multi loop candidates
        for (const auto& [i, st]: Mio_[j])
        {
#ifdef HELIX_LENGTH
            // N -> ( M )
            auto newscore = st.alpha + param_->score_multi_loop(i, j) + opts.additional_paired_score(i, j);
            add_probability(i, j, exp(newscore + beta_or_pruned(Nio_[j], i) - log_partition_coefficient)); // TBType::N_MULTI_LOOP
#else
            // C -> ( M )
            auto newscore = st.alpha + param_->score_multi_loop(i, j) + opts.additional_paired_score(i, j);
            add_probability(i, j, exp(newscore + beta_or_pruned(Cio_[j], i) - log_partition_coefficient)); // TBType::C_MULTI_LOOP
#endif
        }

#ifdef HELIX_LENGTH
        // N: isolated closed loops
        if (opts.max_helix > 0)
        {
            for (const auto& [i, st]: Nio_[j])
            {
                // C -> ((( N ))) ; helix (< max_helix_length)
                ScoreType lp = ScoreType(0.);
                for (auto m=2; m<=opts.max_helix; m++)
                {
                    if (i-(m-1)<1 || j+(m-1)>L || !opts.allow_paired(seq, i-(m-1), j+(m-1))) break;
                    lp += opts.additional_paired_score(i-(m-1), j+(m-1));
                    auto newscore = st.alpha + param_->score_helix(i-(m-1), j+(m-1), m) + lp;
                    auto p = exp(newscore + beta_or_pruned(Cio_[j+(m-1)], i-(m-1)) - log_partition_coefficient); // TBType::C_HELIX
                    for (auto k=2; k<=m; k++)
                        add_probability(i-(k-1), j+(k-1), p);
                }
            }
        }

        // E: extended helices
        for (const auto& [i, st]: Eio_[j])
        {
            // E -> ( E ) ; extended helix longer than max_helix_length
            if (i-1>=1 && j+1<=L && opts.allow_paired(seq, i-1, j+1))
            {
                auto newscore = st.alpha + param_->score_single_loop(i-1, j+1, i, j) + opts.additional_paired_score(i-1, j+1);
                add_probability(i-1, j+1, exp(newscore + beta_or_pruned(Eio_[j+1], i-1) - log_partition_coefficient)); // TBType::E_HELIX
            }

            if (opts.max_helix > 0)
            {
                // C -> ((( E ))) ; helix (= max_helix_length)
                ScoreType lp = ScoreType(0.);
                u_int32_t m;
                for (m=2; m<=opts.max_helix; m++)
                {
                    if (i-(m-1)<1 || j+(m-1)>L || !opts.allow_paired(seq, i-(m-1), j+(m-1))) break;
                    lp += opts.additional_paired_score(i-(m-1), j+(m-1));
                }
                if (m>opts.max_helix && i-(m-1)>=1 && j+(m-1)<=L && opts.allow_paired(seq, i-(m-1), j+(m-1)))
                {
                    lp += opts.additional_paired_score(i-(m-1), j+(m-1));
                    auto newscore = st.alpha + param_->score_helix(i-(m-1), j+(m-1), m) + lp;
                    auto p = exp(newscore + beta_or_pruned(Cio_[j+(m-1)], i-(m-1)) - log_partition_coefficient); // TBType::C_HELIX_E
                    for (auto k=2; k<=m; k++)
                        add_probability(i-(k-1), j+(k-1), p);
                }
            }
        }
#endif

        // C: closed loops
        for (const auto& [i, st]: Cio_[j])
        {
#ifdef HELIX_LENGTH
            // N -> ( ... C ... )
            if (i>1 && j<L)
            {
                for (auto p=i-1; p>=1 && (i-1)-(p+1)+1<=opts.max_internal && allow_unpaired_range[p]>=i; --p) 
                {
                    auto q = next_pair[seq[p-1]].size()>0 ? next_pair[seq[p-1]][j] : 0;
                    while (q>0 && allow_unpaired_range[j]>=q && ((i-1)-(p+1)+1)+((q-1)-(j+1)+1)<=opts.max_internal)
                    {
                        if (opts.allow_paired(seq, p, q) && (i-p>1 || q-j>1))
                        {
                            auto newscore = st.alpha + param_->score_single_loop(p, q, i, j) + opts.additional_paired_score(p, q);
                            add_probability(p, q, exp(newscore + beta_or_pruned(Nio_[q], p) - log_partition_coefficient)); // TBType::N_INTERNAL_LOOP
                        }
                        q = next_pair[seq[p-1]][q];
                    }
                }
            }
#else
            // C -> ( ... C ... )
            if (i>1 && j<L)
            {
                for (auto p=i-1; p>=1 && (i-1)-(p+1)+1<=opts.max_internal && allow_unpaired_range[p]>=i; --p) 
                {
                    auto q = next_pair[seq[p-1]].size()>0 ? next_pair[seq[p-1]][j] : 0;
                    while (q>0 && allow_unpaired_range[j]>=q && ((i-1)-(p+1)+1)+((q-1)-(j+1)+1)<=opts.max_internal)
                    {
                        if (opts.allow_paired(seq, p, q))
                        {
                            auto newscore = st.alpha + param_->score_single_loop(p, q, i, j) + opts.additional_paired_score(p, q);
                            add_probability(p, q, exp(newscore + beta_or_pruned(Cio_[q], p) - log_partition_coefficient)); // TBType::C_INTERNAL_LOOP
                        }
                        q = next_pair[seq[p-1]][q];
                    }
                }
            }
#endif
        }
    }

    // Visiting right endpoints in order produces sorted sparse output rows
    // even when a single left endpoint has many possible partners.
    for (u_int32_t j=1; j<=L; ++j)
        for (const auto& [i, p]: by_right[j])
            if (p>0 && p>=opts.bpp_cutoff)
                result[i].emplace_back(j, std::min(p, 1.0f));
    return result;
}

template <typename P, typename S>
auto LinFold<P, S>::storage_stats() const -> std::tuple<size_t, size_t, size_t>
{
    size_t states = Fv_.size() + Fio_.size(), buckets = 0, max_beam = 0;
    auto count = [&](const auto& table) {
        for (const auto& row : table)
        {
            states += row.size();
            buckets += row.bucket_count();
            max_beam = std::max(max_beam, row.size());
        }
    };
    count(Hv_); count(Cv_); count(Mv_); count(M1v_); count(M2v_);
    count(Hio_); count(Cio_); count(Mio_); count(M1io_); count(M2io_);
#ifdef HELIX_LENGTH
    count(Nv_); count(Ev_); count(Nio_); count(Eio_);
#endif
    return {states, buckets, max_beam};
}

// instantiation
#include "../param/turner.h"
#include "../param/contrafold.h"
#include "../param/positional_bl.h"
#include "../param/positional.h"
#include "../param/mix.h"
template class LinFold<TurnerNearestNeighbor>;
template class LinFold<CONTRAfoldNearestNeighbor>;
template class LinFold<PositionalNearestNeighborBL>;
template class LinFold<MixedNearestNeighborBL>;
template class LinFold<PositionalNearestNeighbor>;
template class LinFold<MixedNearestNeighbor>;
template class LinFold<MixedNearestNeighbor1D>;
