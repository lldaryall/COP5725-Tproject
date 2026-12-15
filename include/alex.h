// ALEX (Ding et al., SIGMOD '20): read path, bulk loading, and inserts.
//
// Implemented (weeks 3-4, read path):
//   - Data nodes: a Gapped Array of keys and payloads with a bitmap, a linear
//     model, model-based placement at bulk load, and lookup by model
//     prediction plus exponential search.
//   - Model (internal) nodes: a linear model over a power-of-two pointer
//     array, where a child may own 2^k consecutive (duplicate) pointers.
//   - Bulk loading: recursive, cost-model driven, using the fanout tree to
//     choose each model node's fanout and to merge cheap neighbouring
//     children (paper Sec. 4.3; Algorithm 4).
//   - The cost model (paper Sec. 4.2): expected exponential-search iterations
//     and expected shifts per insert for a data node, plus traversal and
//     model-size terms, with the reference implementation's weights.
//
// Implemented (weeks 7-8, write path; paper Sec. 4.4-4.6):
//   - Data node inserts into gaps, shifting toward the closest gap.
//   - Automatic expansion at kMaxDensity, scaling or retraining the model,
//     and leaving the gaps at one end for append-mostly nodes.
//   - Runtime cost tracking per data node (lookups, exponential-search
//     iterations, inserts, shifts) compared against the cost model's
//     expectation, triggering adaptation on significant or catastrophic
//     deviation.
//   - Sideways and downward splits, with the cost model choosing between
//     expanding a data node in place and splitting it in two.
//   - Root expansion for inserts outside the indexed key domain.
//
// Deliberately not implemented: deletes (the benchmark never erases), range
// scans and the sibling links they would need, and splitting upwards, which
// the reference also leaves off by default.
//
// Keys equal to UINT64_MAX are reserved for the gap sentinel.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "datasets.h"
#include "linear_model.h"

namespace cop5725 {
namespace alex {

using Value = std::pair<Key, uint64_t>;

// Cost model weights and densities, from the reference implementation
// (alex_base.h, alex_nodes.h).
constexpr double kExpSearchIterationsWeight = 20;
constexpr double kShiftsWeight = 0.5;
constexpr double kNodeLookupsWeight = 20;
constexpr double kModelSizeWeight = 5e-7;
constexpr double kInitDensity = 0.7;  // data node density after bulk load
constexpr double kMaxDensity = 0.8;   // expansion threshold
constexpr double kMinDensity = 0.6;   // density after expansion
constexpr Key kEndSentinel = std::numeric_limits<Key>::max();

// A data node that shifts more than this per insert is considered beyond
// repair by expansion alone and is split immediately.
constexpr double kCatastrophicShiftsPerInsert = 100;
// A node counts as append-mostly, and so expands with its gaps at one end,
// once this fraction of its inserts has fallen outside its key range.
constexpr double kAppendMostlyThreshold = 0.9;
// When to grow the indexed key domain after out-of-domain inserts.
constexpr int kMinOutOfDomainKeys = 5;
constexpr int kMaxOutOfDomainKeys = 1000;
constexpr int kOutOfDomainToleranceFactor = 2;

struct Params {
  // Fraction of operations expected to be inserts; weights the shift term of
  // the cost model. The reference implementation defaults to 1.
  double expected_insert_frac = 1.0;
  // Maximum node size in bytes; bounds data node slots and model node fanout.
  size_t max_node_bytes = size_t(1) << 24;
  // Per-data-node metadata footprint charged by the cost model's model-size
  // term. The weights (kModelSizeWeight etc.) were tuned against the
  // reference's 208-byte AlexDataNode<uint64_t, uint64_t>, so charging our
  // smaller struct would tilt the cost model towards many more, smaller data
  // nodes than ALEX builds. Memory accounting still uses our real sizes.
  double data_node_cost_bytes = 208;
  // Fit data node models exactly as the reference does (raw long double
  // sums) instead of our more precise offset fit. Only for validation: it
  // makes structure comparisons bit-exact.
  bool reference_model_fit = false;
  // Cost-model-driven adaptation. With this off, data nodes still expand, and
  // still split once they reach the node size limit, but a node whose observed
  // cost has drifted away from the cost model's expectation is left alone.
  // This is the weeks 9-10 ablation that separates ALEX's adaptivity from the
  // Gapped Array's own tolerance for inserts.
  bool adapt = true;
};

// Least-squares data node model for keys v[0..n), positions 0..n-1.
inline LinearModel fit_data_model(const Value* v, int n, const Params& p) {
  auto key_at = [&](size_t i) { return v[i].first; };
  return p.reference_model_fit ? fit_linear_reference(n, key_at) : fit_linear(n, key_at);
}

// Smallest power of two >= x, and floor(log2(x)). Both assume x >= 1.
inline int pow2_round_up(int x) {
  int p = 1;
  while (p < x) p <<= 1;
  return p;
}
inline int log2_round_down(int x) {
  int r = 0;
  while (x >>= 1) ++r;
  return r;
}

// Index of the lowest / highest set bit of a non-zero word. Used to scan the
// data node bitmap for gaps a word at a time.
inline int lowest_set_bit(uint64_t x) {
  int n = 0;
  if (!(x & 0xFFFFFFFFull)) { n += 32; x >>= 32; }
  if (!(x & 0xFFFFull)) { n += 16; x >>= 16; }
  if (!(x & 0xFFull)) { n += 8; x >>= 8; }
  if (!(x & 0xFull)) { n += 4; x >>= 4; }
  if (!(x & 0x3ull)) { n += 2; x >>= 2; }
  if (!(x & 0x1ull)) { n += 1; }
  return n;
}
inline int highest_set_bit(uint64_t x) {
  int n = 63;
  if (!(x >> 32)) { n -= 32; x <<= 32; }
  if (!(x >> 48)) { n -= 16; x <<= 16; }
  if (!(x >> 56)) { n -= 8; x <<= 8; }
  if (!(x >> 60)) { n -= 4; x <<= 4; }
  if (!(x >> 62)) { n -= 2; x <<= 2; }
  if (!(x >> 63)) { n -= 1; }
  return n;
}

struct Node {
  explicit Node(bool leaf, int lvl) : is_leaf(leaf), level(lvl) {}
  bool is_leaf;
  uint8_t duplication_factor = 0;  // owns 2^duplication_factor parent slots
  int level;
  double cost = 0;  // expected cost per key as a data node (cost model)
  LinearModel model;
};

struct ModelNode : Node {
  explicit ModelNode(int lvl) : Node(false, lvl) {}
  int num_children = 0;
  std::unique_ptr<Node*[]> children;

  int slot_for(Key k) const { return model.predict_clamped(k, num_children); }
  Node* child_for(Key k) const { return children[slot_for(k)]; }
};

struct DataNode : Node {
  explicit DataNode(int lvl) : Node(true, lvl) {}

  std::unique_ptr<Key[]> keys;  // gaps hold the next key to their right
  std::unique_ptr<uint64_t[]> payloads;
  std::unique_ptr<uint64_t[]> bitmap;  // bit set = slot holds a real key
  int capacity = 0;
  int num_keys = 0;
  int bitmap_words = 0;
  int max_slots = std::numeric_limits<int>::max();  // size limit, in slots

  // Recomputed on every (re)build. The node expands once num_keys reaches
  // expansion_threshold. contraction_threshold is recorded for completeness;
  // nothing contracts, because the index never erases.
  double expansion_threshold = 1;
  double contraction_threshold = 0;

  // Cost model expectations recorded when the node was built; the adaptation
  // logic compares these against what the node actually costs.
  double expected_avg_exp_search_iterations = 0;
  double expected_avg_shifts = 0;

  // Observed costs since the node was last (re)built. Lookups update the
  // search counters through a const find(), hence mutable.
  mutable long long num_exp_search_iterations = 0;
  mutable long long num_lookups = 0;
  long long num_shifts = 0;
  long long num_inserts = 0;

  // Inserts outside [min_key, max_key] are appends; ALEX expands an
  // append-mostly node with its gaps at the end being appended to.
  Key min_key = kEndSentinel;
  Key max_key = 0;
  long long num_right_out_of_bounds_inserts = 0;
  long long num_left_out_of_bounds_inserts = 0;

  // Set when no split has managed to separate this node's keys, which happens
  // when they all collapse to the same double and no linear model can route
  // them apart. Such a node only ever expands, as bulk loading also allows.
  bool unsplittable = false;

  // Slots needed to hold n keys at `density`, always leaving at least one gap.
  // Computed in double and clamped before the cast: inserts can grow a node
  // that cannot be split (see `unsplittable`), and n / density out of int
  // range would otherwise be undefined rather than merely impossible.
  static int capacity_for(int n, double density) {
    const double slots = std::max(n / density, static_cast<double>(n) + 1);
    return static_cast<int>(
        std::min(slots, static_cast<double>(std::numeric_limits<int>::max())));
  }

  bool is_occupied(int pos) const { return (bitmap[pos >> 6] >> (pos & 63)) & 1; }

  Key first_key() const {
    for (int i = 0; i < capacity; ++i)
      if (is_occupied(i)) return keys[i];
    return kEndSentinel;  // empty node: no key is smaller than this
  }
  Key last_key() const {
    for (int i = capacity - 1; i >= 0; --i)
      if (is_occupied(i)) return keys[i];
    return 0;  // empty node: no key is larger than this
  }

  // Appends the occupied values in slot range [left, right) to `out`.
  void extract(int left, int right, std::vector<Value>& out) const {
    out.reserve(out.size() + static_cast<size_t>(num_keys));
    for (int i = left; i < right; ++i)
      if (is_occupied(i)) out.emplace_back(keys[i], payloads[i]);
  }

  // Bulk loads sorted keys at kInitDensity. `trained` is the model fitted on
  // dense positions 0..n-1, or null to fit here.
  void bulk_load(const Value* v, int n, const LinearModel* trained) {
    allocate(capacity_for(n, kInitDensity));
    model = trained ? *trained : fit_linear(n, [&](size_t i) { return v[i].first; });
    if (n > 0) model.expand(static_cast<double>(capacity) / n);
    place_sorted(v, n);
  }

  // Rebuilds this node from values taken out of an existing node, at
  // kMinDensity. keep_left / keep_right pack the keys against one end so the
  // gaps sit where an append-mostly workload will need them (reference
  // AlexDataNode::bulk_load_from_existing).
  void load_from_existing(const Value* v, int n, const LinearModel* trained,
                          bool keep_left, bool keep_right, const Params& p) {
    allocate(capacity_for(n, kMinDensity));
    model = trained ? *trained : fit_data_model(v, n, p);
    if (n > 0) {
      if (keep_left || keep_right) {
        model.expand(1.0 / kMaxDensity);
        if (keep_right) model.b += capacity - n / kMaxDensity;
      } else {
        model.expand(static_cast<double>(capacity) / n);
      }
    }
    place_sorted(v, n);
  }

  // Grows to `target_density` and re-places the keys. The model is scaled to
  // the new capacity unless the node is small or `force_retrain`, in which
  // case it is refitted (reference AlexDataNode::resize).
  void resize(double target_density, bool force_retrain, bool keep_left, bool keep_right,
              const Params& p) {
    if (num_keys == 0) return;
    std::vector<Value> vals;
    extract(0, capacity, vals);
    const int n = static_cast<int>(vals.size());
    const int old_capacity = capacity;
    const int new_capacity = capacity_for(n, target_density);
    if (n < 50 || force_retrain) {
      model = fit_data_model(vals.data(), n, p);
      if (keep_left) {
        model.expand(static_cast<double>(old_capacity) / n);
      } else if (keep_right) {
        model.expand(static_cast<double>(old_capacity) / n);
        model.b += new_capacity - old_capacity;
      } else {
        model.expand(static_cast<double>(new_capacity) / n);
      }
    } else if (keep_right) {
      model.b += new_capacity - old_capacity;
    } else if (!keep_left) {
      model.expand(static_cast<double>(new_capacity) / old_capacity);
    }
    allocate(new_capacity);
    place_sorted(vals.data(), n);
  }

  // Index of the slot holding k, or -1.
  int find_key(Key k) const {
    ++num_lookups;
    int predicted = model.predict_clamped(k, capacity);
    int pos = exponential_search_upper_bound(predicted, k) - 1;
    return (pos < 0 || keys[pos] != k) ? -1 : pos;
  }

  // First slot in [0, capacity) whose key is > k, searching outward from m.
  int exponential_search_upper_bound(int m, Key k) const {
    int bound = 1, l, r;
    if (keys[m] > k) {
      int size = m;
      while (bound < size && keys[m - bound] > k) {
        bound *= 2;
        ++num_exp_search_iterations;
      }
      l = m - std::min(bound, size);
      r = m - bound / 2;
    } else {
      int size = capacity - m;
      while (bound < size && keys[m + bound] <= k) {
        bound *= 2;
        ++num_exp_search_iterations;
      }
      l = m + bound / 2;
      r = m + std::min(bound, size);
    }
    return static_cast<int>(std::upper_bound(keys.get() + l, keys.get() + r, k) - keys.get());
  }

  // First slot at or after `pos` that holds a real key, or capacity. Scans the
  // bitmap a word at a time, as the reference's get_next_filled_position does:
  // an append into a node whose gaps trail its last key starts this scan in
  // the gaps, and a slot-by-slot scan made every such append O(capacity).
  int next_filled(int pos, bool exclusive) const {
    if (exclusive) ++pos;
    if (pos >= capacity) return capacity;
    int w = pos >> 6;
    uint64_t word = bitmap[w] & ~((uint64_t(1) << (pos & 63)) - 1);
    for (;;) {
      if (word) return std::min((w << 6) + lowest_set_bit(word), capacity);
      if (++w >= bitmap_words) return capacity;
      word = bitmap[w];
    }
  }

  // {slot to insert k at, upper bound of k}. The insert slot is as close to
  // the model's prediction as correctness allows (reference
  // AlexDataNode::find_insert_position).
  std::pair<int, int> find_insert_position(Key k) const {
    const int predicted = model.predict_clamped(k, capacity);
    const int pos = exponential_search_upper_bound(predicted, k);
    if (predicted <= pos || is_occupied(pos)) return {pos, pos};
    return {std::min(predicted, next_filled(pos, true) - 1), pos};
  }

  // Nearest slot to `pos` whose bit is clear (ties go left), or -1 if the node
  // is full. `pos` itself counts if it is a gap.
  int closest_gap(int pos) const {
    pos = std::min(pos, capacity - 1);
    const int right = next_gap_at_or_after(pos);
    const int left = prev_gap_at_or_before(pos);
    if (left < 0) return right;
    if (right < 0) return left;
    return (pos - left <= right - pos) ? left : right;
  }

  // Inserts into a slot known to be a gap, then rewrites the gaps to its left
  // so each still holds the first real key to its right.
  void insert_element_at(Key k, uint64_t payload, int pos) {
    place(pos, {k, payload});
    for (--pos; pos >= 0 && !is_occupied(pos); --pos) keys[pos] = k;
  }

  // Shifts the keys between `pos` and the closest gap by one to make room.
  // Returns the slot the key ended up in.
  int insert_using_shifts(Key k, uint64_t payload, int pos) {
    const int gap = closest_gap(pos);
    bitmap[gap >> 6] |= uint64_t(1) << (gap & 63);
    if (gap >= pos) {
      for (int i = gap; i > pos; --i) {
        keys[i] = keys[i - 1];
        payloads[i] = payloads[i - 1];
      }
      insert_element_at(k, payload, pos);
      num_shifts += gap - pos;
      return pos;
    }
    for (int i = gap; i < pos - 1; ++i) {
      keys[i] = keys[i + 1];
      payloads[i] = payloads[i + 1];
    }
    insert_element_at(k, payload, pos - 1);
    num_shifts += pos - gap - 1;
    return pos - 1;
  }

  // Inserts k, expanding first if the node has reached its expansion
  // threshold. Returns {fail, slot}; a non-zero fail means nothing was
  // inserted and the caller has to restructure the node:
  //   0  inserted (the node may have expanded first)
  //   1  observed cost deviates significantly from the cost model
  //   2  observed or expected shifts per insert are catastrophic
  //   3  the node is at its size limit and cannot expand further
  //  -1  the key is already present
  // *expansions is incremented on each automatic expansion.
  std::pair<int, int> insert(Key k, uint64_t payload, const Params& p,
                             long long* expansions) {
    // A node whose keys all collapse to one double cannot be routed apart by
    // any model, so splitting it cannot help; let it expand instead.
    const bool may_split = !unsplittable && num_keys > 1 &&
                           static_cast<double>(min_key) < static_cast<double>(max_key);
    if (may_split && p.adapt && num_inserts % 64 == 0 && catastrophic_cost()) return {2, -1};

    if (num_keys >= expansion_threshold) {
      if (may_split) {
        if (p.adapt && significant_cost_deviation()) return {1, -1};
        if (p.adapt && catastrophic_cost()) return {2, -1};
        if (num_keys > max_slots * kMinDensity) return {3, -1};
      }
      resize(kMinDensity, false, is_append_mostly_right(), is_append_mostly_left(), p);
      ++*expansions;
    }

    const std::pair<int, int> positions = find_insert_position(k);
    const int upper_bound = positions.second;
    // The last slot holding a given value is always a real key, never a gap,
    // so this is an exact duplicate test.
    if (upper_bound > 0 && keys[upper_bound - 1] == k) return {-1, upper_bound - 1};

    int pos = positions.first;
    if (pos < capacity && !is_occupied(pos)) insert_element_at(k, payload, pos);
    else pos = insert_using_shifts(k, payload, pos);

    ++num_keys;
    ++num_inserts;
    if (k > max_key) {
      max_key = k;
      ++num_right_out_of_bounds_inserts;
    }
    if (k < min_key) {
      min_key = k;
      ++num_left_out_of_bounds_inserts;
    }
    return {0, pos};
  }

  // ---- observed cost, for the adaptation decisions ----

  double shifts_per_insert() const {
    return num_inserts ? static_cast<double>(num_shifts) / num_inserts : 0;
  }
  double frac_inserts() const {
    const long long ops = num_inserts + num_lookups;
    return ops ? static_cast<double>(num_inserts) / ops : 0;
  }
  double empirical_cost() const {
    const long long ops = num_inserts + num_lookups;
    if (ops == 0) return 0;
    return kExpSearchIterationsWeight * static_cast<double>(num_exp_search_iterations) / ops +
           kShiftsWeight * shifts_per_insert() * frac_inserts();
  }
  // True when the node costs much more than the cost model predicted, and
  // enough more than a tree traversal that restructuring can pay for itself.
  bool significant_cost_deviation() const {
    const double observed = empirical_cost();
    return model.a != 0 && observed > kNodeLookupsWeight && observed > 1.5 * cost;
  }
  // True when shifting dominates so badly that only a split will help.
  bool catastrophic_cost() const {
    return (model.a != 0 && shifts_per_insert() > kCatastrophicShiftsPerInsert) ||
           expected_avg_shifts > kCatastrophicShiftsPerInsert;
  }
  bool is_append_mostly_right() const {
    return num_inserts > 0 &&
           static_cast<double>(num_right_out_of_bounds_inserts) / num_inserts >
               kAppendMostlyThreshold;
  }
  bool is_append_mostly_left() const {
    return num_inserts > 0 &&
           static_cast<double>(num_left_out_of_bounds_inserts) / num_inserts >
               kAppendMostlyThreshold;
  }
  void reset_stats() {
    num_exp_search_iterations = 0;
    num_lookups = 0;
    num_shifts = 0;
    num_inserts = 0;
    num_right_out_of_bounds_inserts = 0;
    num_left_out_of_bounds_inserts = 0;
  }

  size_t data_bytes() const {
    return size_t(capacity) * (sizeof(Key) + sizeof(uint64_t)) + bitmap_words * sizeof(uint64_t);
  }

 private:
  void place(int pos, const Value& kv) {
    keys[pos] = kv.first;
    payloads[pos] = kv.second;
    bitmap[pos >> 6] |= uint64_t(1) << (pos & 63);
  }

  void allocate(int cap) {
    capacity = cap;
    bitmap_words = (cap + 63) / 64;
    keys.reset(new Key[cap]);
    payloads.reset(new uint64_t[cap]());
    bitmap.reset(new uint64_t[bitmap_words]());
  }

  // Places sorted keys at their model-predicted slots (or the next free slot
  // to the right), keeping enough room at the end for the remaining keys,
  // then fills each gap with the key to its right. The model must already map
  // keys to slots. This is the reference's three near-identical placement
  // loops (bulk_load, bulk_load_from_existing, resize) in one place.
  void place_sorted(const Value* v, int n) {
    num_keys = n;
    if (n == 0) {
      std::fill(keys.get(), keys.get() + capacity, kEndSentinel);
      expansion_threshold = capacity;
      contraction_threshold = 0;
      return;
    }
    int last = -1;
    for (int i = 0; i < n; ++i) {
      int pos = std::max(model.predict_clamped(v[i].first, capacity), last + 1);
      if (capacity - pos < n - i) {
        // Not enough room left: pack the remaining keys at the end.
        pos = capacity - (n - i);
        for (int j = last + 1; j < pos; ++j) keys[j] = v[i].first;
        for (int j = i; j < n; ++j, ++pos) place(pos, v[j]);
        last = capacity - 1;
        break;
      }
      for (int j = last + 1; j < pos; ++j) keys[j] = v[i].first;
      place(pos, v[i]);
      last = pos;
    }
    for (int j = last + 1; j < capacity; ++j) keys[j] = kEndSentinel;
    expansion_threshold =
        std::min(std::max(capacity * kMaxDensity, static_cast<double>(n + 1)),
                 static_cast<double>(capacity));
    contraction_threshold = capacity * kMinDensity;
    min_key = v[0].first;
    max_key = v[n - 1].first;
  }

  // Bits at or beyond `capacity` are always clear, so the forward scan has to
  // stop at capacity explicitly rather than trust the last bitmap word.
  int next_gap_at_or_after(int pos) const {
    int w = pos >> 6;
    uint64_t word = ~bitmap[w] & ~((uint64_t(1) << (pos & 63)) - 1);
    for (;;) {
      if (word) {
        const int slot = (w << 6) + lowest_set_bit(word);
        return slot < capacity ? slot : -1;
      }
      if (++w >= bitmap_words) return -1;
      word = ~bitmap[w];
    }
  }

  int prev_gap_at_or_before(int pos) const {
    int w = pos >> 6;
    const int bit = pos & 63;
    const uint64_t mask = bit == 63 ? ~uint64_t(0) : (uint64_t(1) << (bit + 1)) - 1;
    uint64_t word = ~bitmap[w] & mask;
    for (;;) {
      if (word) return (w << 6) + highest_set_bit(word);
      if (--w < 0) return -1;
      word = ~bitmap[w];
    }
  }
};

// ---------------------------------------------------------------------------
// Cost model

struct DataNodeStats {
  double search_iterations = 0;  // expected exponential search iterations
  double shifts = 0;             // expected shifts per insert
};

// Simulates a data node bulk load of v[0..n) with `model` (trained on
// positions 0..n-1) and returns the expected cost per key, mirroring the
// reference's compute_expected_cost / build_node_implicit.
inline double expected_cost(const Value* v, int n, double density, double insert_frac,
                            const LinearModel& trained, DataNodeStats* stats) {
  if (n == 0) {
    if (stats) *stats = {};
    return 0;
  }
  const int capacity = DataNode::capacity_for(n, density);
  LinearModel model = trained;
  model.expand(static_cast<double>(capacity) / n);

  double log_err_sum = 0;
  long long shifts_sum = 0;
  int last = -1, run_start = 0;
  auto accumulate = [&](int actual, int predicted) {
    log_err_sum += std::log2(std::abs(predicted - actual) + 1.0);
    if (actual > last + 1) {  // a gap ends the current dense run
      long long len = last - run_start + 1;
      shifts_sum += len * len / 4;
      run_start = actual;
    }
    last = actual;
  };
  for (int i = 0; i < n; ++i) {
    int predicted = model.predict_clamped(v[i].first, capacity);
    int actual = std::max(predicted, last + 1);
    if (capacity - actual < n - i) {
      actual = capacity - (n - i);
      for (int j = i; j < n; ++j, ++actual)
        accumulate(actual, model.predict_clamped(v[j].first, capacity));
      break;
    }
    accumulate(actual, predicted);
  }
  long long len = last - run_start + 1;
  shifts_sum += len * len / 4;

  DataNodeStats s{log_err_sum / n, static_cast<double>(shifts_sum) / n};
  if (stats) *stats = s;
  return kExpSearchIterationsWeight * s.search_iterations +
         kShiftsWeight * s.shifts * insert_frac;
}

// ---------------------------------------------------------------------------
// Fanout tree (paper Sec. 4.3.2; reference alex_fanout_tree.h)

struct FTNode {
  int level, idx;
  double cost;
  int left, right;  // key range [left, right) within the node's values
  bool use;
  DataNodeStats stats;
  LinearModel model;  // data node model trained on this partition
  int num_keys;
};

// Cost of splitting the node's keys into 2^level equal-width (in the node's
// model space) partitions, each a data node. `node_model` maps the node's
// key domain to [0, 1).
inline double compute_level(const Value* v, int n, const LinearModel& node_model,
                            double total_keys, std::vector<FTNode>& out, int level,
                            int max_data_node_keys, const Params& p) {
  const int fanout = 1 << level;
  LinearModel scaled = node_model;
  scaled.expand(fanout);
  double cost = 0;
  int left = 0;
  for (int i = 0; i < fanout; ++i) {
    int right = left;
    if (i == fanout - 1) {
      right = n;
    } else {
      while (right < n && scaled.predict_clamped(v[right].first, fanout) <= i) ++right;
    }
    FTNode t{level, i, 0, left, right, false, {}, {}, right - left};
    if (right > left) {
      t.model = fit_data_model(v + left, right - left, p);
      t.cost = expected_cost(v + left, right - left, kInitDensity, p.expected_insert_frac,
                             t.model, &t.stats);
      // Too big for one data node: account for the extra level it will need.
      if (right - left > max_data_node_keys) t.cost += kNodeLookupsWeight;
      cost += t.cost * (right - left) / n;
    }
    out.push_back(t);
    left = right;
  }
  const double footprint = p.data_node_cost_bytes + sizeof(void*);
  cost += kNodeLookupsWeight + kModelSizeWeight * fanout * footprint * total_keys / n;
  return cost;
}

// Merges sibling partitions bottom-up while doing so lowers the cost.
inline double merge_nodes_upwards(int start_level, double best_cost, int n, double total_keys,
                                  const Params& p, std::vector<std::vector<FTNode>>& tree) {
  for (int level = start_level; level >= 1; --level) {
    bool merged = false;
    for (int i = 0; i < (1 << level) / 2; ++i) {
      FTNode& l = tree[level][2 * i];
      FTNode& r = tree[level][2 * i + 1];
      FTNode& parent = tree[level - 1][i];
      if (!l.use || !r.use) continue;
      const double size_saving = kModelSizeWeight * p.data_node_cost_bytes * total_keys;
      if (parent.num_keys == 0) {
        l.use = r.use = false;
        parent.use = merged = true;
        best_cost -= size_saving / n;
        continue;
      }
      double saving = l.cost * l.num_keys / parent.num_keys +
                      r.cost * r.num_keys / parent.num_keys - parent.cost +
                      size_saving / parent.num_keys;
      if (saving >= 0) {
        l.use = r.use = false;
        parent.use = merged = true;
        best_cost -= saving * parent.num_keys / n;
      }
    }
    if (!merged) break;
  }
  return best_cost;
}

// Returns {best depth, best cost} and the chosen partitions in key order.
inline std::pair<int, double> find_best_fanout_bottom_up(
    const Value* v, int n, const LinearModel& node_model, double node_cost,
    const LinearModel& node_data_model, const DataNodeStats& node_stats, double total_keys,
    int max_fanout, int max_data_node_keys, const Params& p, std::vector<FTNode>& used) {
  int best_level = 0;
  double best_cost = node_cost + kNodeLookupsWeight;
  std::vector<double> costs{best_cost};
  std::vector<std::vector<FTNode>> tree;
  // Level 0 is "this node as a single child"; it is only used if merging
  // collapses everything back up, in which case it needs a real model.
  tree.push_back({FTNode{0, 0, best_cost, 0, n, false, node_stats, node_data_model, n}});
  for (int fanout = 2, level = 1; fanout <= max_fanout; fanout *= 2, ++level) {
    std::vector<FTNode> nodes;
    double cost = compute_level(v, n, node_model, total_keys, nodes, level, max_data_node_keys, p);
    costs.push_back(cost);
    size_t c = costs.size();
    // Stop once the cost has risen for two consecutive levels.
    if (c >= 3 && costs[c - 1] > costs[c - 2] && costs[c - 2] > costs[c - 3]) break;
    if (cost < best_cost) {
      best_cost = cost;
      best_level = level;
    }
    tree.push_back(std::move(nodes));
  }
  for (FTNode& t : tree[best_level]) t.use = true;
  best_cost = merge_nodes_upwards(best_level, best_cost, n, total_keys, p, tree);

  used.clear();
  for (int level = 0; level <= best_level; ++level)
    for (const FTNode& t : tree[level])
      if (t.use) used.push_back(t);
  std::sort(used.begin(), used.end(), [&](const FTNode& a, const FTNode& b) {
    return (a.idx << (best_level - a.level)) < (b.idx << (best_level - b.level));
  });
  return {best_level, best_cost};
}

// ---------------------------------------------------------------------------
// The index

class Alex {
 public:
  explicit Alex(Params p = {}) : params_(p) {
    if (p.max_node_bytes < 1024) throw std::invalid_argument("max_node_bytes too small");
    max_data_node_slots_ = static_cast<int>(p.max_node_bytes / sizeof(Value));
    max_fanout_ = static_cast<int>(p.max_node_bytes / sizeof(void*));
    // The superroot is a one-child model node above the root, as in the
    // reference. It gives every data node a parent model node, so splitting
    // the root needs no special case, and its model records the key domain
    // the index currently covers.
    superroot_ = new ModelNode(-1);
    superroot_->num_children = 1;
    superroot_->children.reset(new Node*[1]());
    auto* empty = new DataNode(0);
    empty->max_slots = max_data_node_slots_;
    empty->bulk_load(nullptr, 0, nullptr);
    set_root(empty);
  }
  ~Alex() {
    destroy(root_);
    delete superroot_;
  }
  Alex(const Alex&) = delete;
  Alex& operator=(const Alex&) = delete;

  void bulk_load(const Value* v, size_t n_in) {
    if (num_keys_ > 0) throw std::logic_error("ALEX bulk_load on a non-empty index");
    if (n_in > static_cast<size_t>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("too many keys for a single bulk load");
    const int n = static_cast<int>(n_in);
    if (n > 0 && v[n - 1].first == kEndSentinel)
      throw std::invalid_argument("key UINT64_MAX is reserved by ALEX");
    num_keys_ = n;
    total_keys_ = n;

    LinearModel root_range;  // maps [min_key, max_key] to [0, 1]
    if (n > 1 && v[n - 1].first > v[0].first) {
      root_range.a = 1.0 / (static_cast<double>(v[n - 1].first) - static_cast<double>(v[0].first));
      root_range.b = -static_cast<double>(v[0].first) * root_range.a;
    }
    LinearModel data_model = fit_data_model(v, n, params_);
    DataNodeStats stats;
    double cost = expected_cost(v, n, kInitDensity, params_.expected_insert_frac, data_model, &stats);

    destroy(root_);  // the empty data node the constructor made
    root_ = nullptr;
    set_root(build(v, n, root_range, cost, data_model, stats, 0));
    update_superroot_key_domain();
  }

  bool find(Key k, uint64_t& payload) const {
    if (k == kEndSentinel) return false;  // reserved; trailing gaps hold it
    const DataNode* leaf = leaf_for(k);
    int pos = leaf->find_key(k);
    if (pos < 0) return false;
    payload = leaf->payloads[pos];
    return true;
  }

  // Inserts k unless it is already present. Returns whether it was inserted.
  // This is paper Algorithm 2 plus Sec. 4.5-4.6: the data node absorbs the
  // insert if it can, otherwise it is expanded, retrained, or split, and the
  // insert is retried.
  bool insert(Key k, uint64_t payload) {
    if (k == kEndSentinel) throw std::invalid_argument("key UINT64_MAX is reserved by ALEX");

    // Inserts outside the indexed key domain pile into the outermost data
    // node; once enough have, grow the domain by expanding the root.
    if (k > istats_.key_domain_max) {
      ++istats_.num_keys_above_key_domain;
      if (should_expand_right()) expand_root(k, false);
    } else if (k < istats_.key_domain_min) {
      ++istats_.num_keys_below_key_domain;
      if (should_expand_left()) expand_root(k, true);
    }

    ModelNode* parent = nullptr;
    DataNode* leaf = leaf_for_mutable(k, &parent);
    std::pair<int, int> r = leaf->insert(k, payload, params_, &counters_.data_node_expansions);

    for (int attempt = 0; r.first > 0; ++attempt) {
      if (parent == superroot_) update_superroot_key_domain();
      if (attempt >= kMaxAdaptAttempts) {
        // Restructuring has not helped: the node's keys cannot be routed
        // apart. Let it grow past the size limit, as bulk loading does for
        // the same case, rather than split forever.
        leaf->unsplittable = true;
      } else {
        adapt(parent, leaf, k, r.first);
        leaf = leaf_for_mutable(k, &parent);
      }
      r = leaf->insert(k, payload, params_, &counters_.data_node_expansions);
    }
    if (r.first < 0) return false;  // already present
    ++num_keys_;
    total_keys_ = static_cast<double>(num_keys_);
    return true;
  }

  const DataNode* leaf_for(Key k) const {
    const Node* cur = root_;
    while (!cur->is_leaf) cur = static_cast<const ModelNode*>(cur)->child_for(k);
    return static_cast<const DataNode*>(cur);
  }

  size_t size() const { return num_keys_; }

  struct Stats {
    size_t model_nodes = 0, data_nodes = 0, max_depth = 0;
    size_t index_bytes = 0, data_bytes = 0;
    double avg_key_depth = 0;  // model nodes traversed, averaged over keys
    double avg_expected_search_iterations = 0;  // cost-model expectation
    // Adaptation counters, cumulative since bulk load.
    size_t data_node_expansions = 0;  // expand and scale (or rescale) in place
    size_t expand_and_retrains = 0;   // expand and refit the model
    size_t downward_splits = 0;
    size_t sideways_splits = 0;
    size_t model_node_expansions = 0;  // parent pointer arrays grown
    size_t root_expansions = 0;        // key domain grown
  };

  Stats stats() const {
    Stats s;
    double depth_sum = 0, iter_sum = 0;
    visit(root_, 0, [&](const Node* node, size_t depth) {
      s.max_depth = std::max(s.max_depth, depth);
      if (node->is_leaf) {
        auto d = static_cast<const DataNode*>(node);
        ++s.data_nodes;
        s.index_bytes += sizeof(DataNode);
        s.data_bytes += d->data_bytes();
        depth_sum += double(depth) * d->num_keys;
        iter_sum += d->expected_avg_exp_search_iterations * d->num_keys;
      } else {
        auto m = static_cast<const ModelNode*>(node);
        ++s.model_nodes;
        s.index_bytes += sizeof(ModelNode) + m->num_children * sizeof(Node*);
      }
    });
    if (num_keys_) {
      s.avg_key_depth = depth_sum / num_keys_;
      s.avg_expected_search_iterations = iter_sum / num_keys_;
    }
    s.data_node_expansions = static_cast<size_t>(counters_.data_node_expansions);
    s.expand_and_retrains = counters_.expand_and_retrains;
    s.downward_splits = counters_.downward_splits;
    s.sideways_splits = counters_.sideways_splits;
    s.model_node_expansions = counters_.model_node_expansions;
    s.root_expansions = counters_.root_expansions;
    return s;
  }

  // Calls fn(node, depth) once per distinct node (duplicate pointers skipped).
  template <class Fn>
  void visit(const Node* node, size_t depth, Fn&& fn) const {
    if (!node) return;
    fn(node, depth);
    if (node->is_leaf) return;
    auto m = static_cast<const ModelNode*>(node);
    for (int i = 0; i < m->num_children; ++i)
      if (i == 0 || m->children[i] != m->children[i - 1]) visit(m->children[i], depth + 1, fn);
  }

  const Node* root() const { return root_; }

 private:
  // How many times an insert may restructure before we conclude that no model
  // can separate the node's keys. Each split halves a node, so two or three
  // rounds is already more than a well-behaved node ever needs.
  static constexpr int kMaxAdaptAttempts = 10;

  // Builds the subtree for v[0..n). `range` maps this node's key domain to
  // [0, 1); `cost` is the expected cost of making it one data node with
  // `data_model`. Follows the reference bulk_load_node.
  Node* build(const Value* v, int n, const LinearModel& range, double cost,
              const LinearModel& data_model, const DataNodeStats& stats, int level) {
    const int max_data_node_keys = static_cast<int>(max_data_node_slots_ * kInitDensity);
    // Models see keys as doubles, so keys that round to the same double can
    // never be routed apart: near 2^63 consecutive doubles are 2048 apart.
    // Splitting such a node would recurse forever, so it becomes one
    // (possibly oversized) data node; lookups stay exact because the
    // exponential search compares integer keys. Likewise for a zero or
    // non-finite range model.
    const bool can_split = n > 1 && range.a > 0 && std::isfinite(range.a) &&
                           std::isfinite(range.b) &&
                           static_cast<double>(v[0].first) < static_cast<double>(v[n - 1].first);

    if (!can_split || (n <= max_data_node_keys && cost < kNodeLookupsWeight)) {
      return make_data_node(v, n, data_model, stats, cost, level);
    }

    std::vector<FTNode> used;
    auto [depth, ft_cost] = find_best_fanout_bottom_up(
        v, n, range, cost, data_model, stats, total_keys_, max_fanout_, max_data_node_keys,
        params_, used);

    if (!(ft_cost < cost || n > max_data_node_keys)) {
      return make_data_node(v, n, data_model, stats, cost, level);
    }

    if (depth == 0) {
      // Fairly uniform but too big for one data node: split to satisfy the
      // node size limit in expectation.
      depth = static_cast<int>(std::log2(double(n) / max_data_node_slots_)) + 1;
      depth = std::min(depth, static_cast<int>(std::log2(double(max_fanout_))));
      used.clear();
      compute_level(v, n, range, total_keys_, used, depth, max_data_node_keys, params_);
    }

    const int fanout = 1 << depth;
    auto* node = new ModelNode(level);
    node->model = range;
    node->model.expand(fanout);
    node->num_children = fanout;
    node->children.reset(new Node*[fanout]());
    node->cost = cost;

    int cur = 0;
    for (const FTNode& t : used) {
      const int dup = depth - t.level;
      const int repeats = 1 << dup;
      // Child key domain = the slice of this node's domain it is routed.
      double lb = (double(cur) / fanout - range.b) / range.a;
      double rb = (double(cur + repeats) / fanout - range.b) / range.a;
      LinearModel child_range;
      if (rb > lb) {
        child_range.a = 1.0 / (rb - lb);
        child_range.b = -child_range.a * lb;
      }
      Node* child = build(v + t.left, t.num_keys, child_range, t.cost, t.model, t.stats, level + 1);
      child->duplication_factor = static_cast<uint8_t>(dup);
      for (int i = cur; i < cur + repeats; ++i) node->children[i] = child;
      cur += repeats;
    }
    if (cur != fanout) throw std::logic_error("ALEX fanout tree did not cover all slots");
    return node;
  }

  DataNode* make_data_node(const Value* v, int n, const LinearModel& model,
                           const DataNodeStats& stats, double cost, int level) {
    auto* d = new DataNode(level);
    d->max_slots = max_data_node_slots_;
    d->bulk_load(v, n, &model);
    d->cost = cost;
    d->expected_avg_exp_search_iterations = stats.search_iterations;
    d->expected_avg_shifts = stats.shifts;
    return d;
  }

  void destroy(Node* node) {
    if (!node) return;
    if (node->is_leaf) {
      delete static_cast<DataNode*>(node);
      return;
    }
    auto* m = static_cast<ModelNode*>(node);
    for (int i = 0; i < m->num_children; ++i)
      if (i == 0 || m->children[i] != m->children[i - 1]) destroy(m->children[i]);
    delete m;
  }

  // ---- write path ----

  void set_root(Node* r) {
    root_ = r;
    r->duplication_factor = 0;
    superroot_->children[0] = r;
    superroot_->level = r->level - 1;
  }

  // Records the key domain the index covers and retrains the superroot on it.
  // Only valid right after bulk loading or while the root is a data node, as
  // in the reference: once the root is a model node its slots already encode
  // the domain, and expand_root maintains the bounds itself.
  void update_superroot_key_domain() {
    istats_.key_domain_min = min_key();
    istats_.key_domain_max = max_key();
    istats_.num_keys_at_last_right_domain_resize = num_keys_;
    istats_.num_keys_at_last_left_domain_resize = num_keys_;
    istats_.num_keys_above_key_domain = 0;
    istats_.num_keys_below_key_domain = 0;
    superroot_->model = LinearModel{};
    if (istats_.key_domain_max > istats_.key_domain_min) {
      superroot_->model.a = 1.0 / (static_cast<double>(istats_.key_domain_max) -
                                   static_cast<double>(istats_.key_domain_min));
      superroot_->model.b = -static_cast<double>(istats_.key_domain_min) * superroot_->model.a;
    }
  }

  DataNode* leaf_for_mutable(Key k, ModelNode** parent_out) {
    ModelNode* parent = superroot_;
    Node* cur = root_;
    while (!cur->is_leaf) {
      parent = static_cast<ModelNode*>(cur);
      cur = parent->child_for(k);
    }
    *parent_out = parent;
    return static_cast<DataNode*>(cur);
  }

  DataNode* first_data_node() const {
    Node* cur = root_;
    while (!cur->is_leaf) cur = static_cast<ModelNode*>(cur)->children[0];
    return static_cast<DataNode*>(cur);
  }
  DataNode* last_data_node() const {
    Node* cur = root_;
    while (!cur->is_leaf) {
      auto* m = static_cast<ModelNode*>(cur);
      cur = m->children[m->num_children - 1];
    }
    return static_cast<DataNode*>(cur);
  }
  Key min_key() const { return first_data_node()->first_key(); }
  Key max_key() const { return last_data_node()->last_key(); }

  // The reference's criteria: the key domain grows once the out-of-domain
  // inserts are either many more than randomness alone would explain, or
  // simply numerous.
  bool should_expand(long long out_of_domain, size_t keys_at_last_resize) const {
    if (root_->is_leaf) return false;  // a data node root absorbs any key
    if (out_of_domain >= kMaxOutOfDomainKeys) return true;
    if (out_of_domain < kMinOutOfDomainKeys || keys_at_last_resize == 0) return false;
    const double expected = double(num_keys_) / double(keys_at_last_resize) - 1;
    return out_of_domain >= kOutOfDomainToleranceFactor * expected;
  }
  bool should_expand_right() const {
    return should_expand(istats_.num_keys_above_key_domain,
                         istats_.num_keys_at_last_right_domain_resize);
  }
  bool should_expand_left() const {
    return should_expand(istats_.num_keys_below_key_domain,
                         istats_.num_keys_at_last_left_domain_resize);
  }

  // Model mapping the keys that parent slots [start, end) cover to [0, 1).
  // Degenerate parent models route every key to one slot; the resulting child
  // model does the same, which the caller detects as "no progress".
  static LinearModel slot_range_model(const ModelNode& parent, int start, int end) {
    LinearModel m;
    if (!(parent.model.a > 0) || !std::isfinite(parent.model.a) ||
        !std::isfinite(parent.model.b))
      return m;
    const double lb = (start - parent.model.b) / parent.model.a;
    const double rb = (end - parent.model.b) / parent.model.a;
    if (!(rb > lb) || !std::isfinite(lb) || !std::isfinite(rb)) return m;
    m.a = 1.0 / (rb - lb);
    m.b = -m.a * lb;
    return m;
  }

  // Restructures `leaf` so the insert that failed can proceed: either expand
  // and retrain it in place, or split it.
  void adapt(ModelNode* parent, DataNode* leaf, Key k, int fail) {
    const int bucket = parent->slot_for(k);
    std::vector<Value> vals;
    leaf->extract(0, leaf->capacity, vals);

    // Catastrophic cost or a node at its size limit always splits; otherwise
    // the cost model decides between splitting and expanding in place. A
    // cost-deviation failure (fail 1) can arrive at the expansion threshold of
    // a node that is already too big to expand, so the size limit is checked
    // here too: without it an append-heavy node kept "expanding and
    // retraining" far past max_node_bytes (6x at 10M keys), and every
    // expansion copied the whole oversized node.
    int depth = 1;
    DataNodeStats whole_stats;
    double whole_cost = 0;
    const bool fits = DataNode::capacity_for(static_cast<int>(vals.size()), kMinDensity) <=
                      leaf->max_slots;
    if (fail < 2 && fits)
      depth = best_split_depth(parent, bucket, vals, &whole_stats, &whole_cost);

    if (depth == 0) {
      leaf->resize(kMinDensity, true, leaf->is_append_mostly_right(),
                   leaf->is_append_mostly_left(), params_);
      leaf->cost = whole_cost;
      leaf->expected_avg_exp_search_iterations = whole_stats.search_iterations;
      leaf->expected_avg_shifts = whole_stats.shifts;
      leaf->reset_stats();
      ++counters_.expand_and_retrains;
      ++counters_.data_node_expansions;
      return;
    }
    split(parent, bucket, std::move(vals));
  }

  // Cost-model choice between expanding the data node in place (0) and
  // splitting it in two (1). This is the reference's
  // fanout_tree::find_best_fanout_existing_node with max_fanout = 2, its
  // default splitting policy. At fanout 2 the reference's merge step is
  // redundant with this comparison - merging the two halves back pays off
  // exactly when splitting was not cheaper to begin with - so it is folded in.
  int best_split_depth(const ModelNode* parent, int bucket, const std::vector<Value>& vals,
                       DataNodeStats* whole_stats, double* whole_cost) const {
    const auto* leaf = static_cast<const DataNode*>(parent->children[bucket]);
    const int n = static_cast<int>(vals.size());
    *whole_cost = 0;
    *whole_stats = {};
    if (n == 0) return 0;

    const int repeats = 1 << leaf->duplication_factor;
    const int start = bucket - bucket % repeats;
    const double insert_frac = leaf->frac_inserts();
    const double footprint = params_.data_node_cost_bytes + sizeof(void*);
    const double model_size_term = kModelSizeWeight * footprint * total_keys_ / n;

    const LinearModel whole_model = fit_data_model(vals.data(), n, params_);
    *whole_cost =
        expected_cost(vals.data(), n, kInitDensity, insert_frac, whole_model, whole_stats);
    const double cost_keep = *whole_cost + kNodeLookupsWeight + model_size_term;

    LinearModel halves = slot_range_model(*parent, start, start + repeats);
    halves.expand(2);
    const int cut = static_cast<int>(
        std::partition_point(vals.begin(), vals.end(), [&](const Value& v) {
          return halves.predict_clamped(v.first, 2) < 1;
        }) - vals.begin());

    double cost_split = kNodeLookupsWeight + 2 * model_size_term;
    const int bounds[3] = {0, cut, n};
    for (int i = 0; i < 2; ++i) {
      const int l = bounds[i], r = bounds[i + 1];
      if (r <= l) continue;
      DataNodeStats s;
      const LinearModel m = fit_data_model(vals.data() + l, r - l, params_);
      cost_split +=
          expected_cost(vals.data() + l, r - l, kInitDensity, insert_frac, m, &s) * (r - l) / n;
    }
    return cost_split < cost_keep ? 1 : 0;
  }

  // Splits the data node at parent slot `bucket` in two, then keeps splitting
  // the fuller half while it is still over the size limit.
  //
  // A split halves the node's slot range. When the keys sit in a sliver of
  // that range - typically appends just past a root expansion, which doubled
  // the domain - one half gets (nearly) every key and is still oversized.
  // Without the follow-up splits, that half went on absorbing inserts until
  // its next threshold and split lopsidedly again, growing ~1.8x per round (to
  // 170x max_slots in tests). Each halving does narrow the slot range, so
  // repeating it right away separates the keys after about log2(range /
  // sliver) rounds, mostly sideways: a parent's pointer array can double up
  // to the fanout limit before a split has to go downwards, so the tree does
  // not deepen per round. (The reference splits once and leaves the oversized
  // half.) A node under the size limit gets one split, as before.
  void split(ModelNode* parent, int bucket, std::vector<Value> vals) {
    for (int round = 0; round < kMaxSplitRounds; ++round) {
      const auto fuller = split_once(parent, bucket, vals);
      parent = fuller.first;
      DataNode* child = fuller.second;
      if (child->num_keys < 2 || child->capacity <= child->max_slots) return;
      // Keys that collapse to one double cannot be separated by any split.
      if (!(static_cast<double>(child->min_key) < static_cast<double>(child->max_key))) return;
      bucket = parent->slot_for(child->min_key);
      vals.clear();
      child->extract(0, child->capacity, vals);
    }
  }

  // Bounds split(): 64 halvings exhaust any 64-bit key range.
  static constexpr int kMaxSplitRounds = 64;

  // One split, sideways if the parent has (or can be given) the pointer
  // slots, downwards otherwise - which includes splitting the root, whose
  // parent is the one-slot superroot. Returns the fuller new child and its
  // parent.
  std::pair<ModelNode*, DataNode*> split_once(ModelNode* parent, int bucket,
                                              const std::vector<Value>& vals) {
    auto* leaf = static_cast<DataNode*>(parent->children[bucket]);
    const int repeats = 1 << leaf->duplication_factor;
    const bool downwards =
        parent == superroot_ ||
        size_t(parent->num_children) * 2 / size_t(repeats) > size_t(max_fanout_);

    if (downwards) {
      const int start = bucket - bucket % repeats;
      auto* node = new ModelNode(leaf->level);
      node->duplication_factor = leaf->duplication_factor;
      node->num_children = 2;
      node->children.reset(new Node*[2]());
      node->model = slot_range_model(*parent, start, start + repeats);
      node->model.expand(2);
      node->cost = leaf->cost;
      DataNode* fuller = make_two_children(node, 0, 2, vals, leaf);
      for (int i = start; i < start + repeats; ++i) parent->children[i] = node;
      const bool at_root = parent == superroot_;
      delete leaf;
      ++counters_.downward_splits;
      if (at_root) set_root(node);
      return {node, fuller};
    }

    int b = bucket;
    // A node with a single parent slot needs the parent's pointer array
    // doubled before it can have two children side by side.
    if (leaf->duplication_factor == 0) b *= model_node_expand(parent, 1);
    const int reps = 1 << leaf->duplication_factor;  // expand() bumped this
    DataNode* fuller = make_two_children(parent, b - b % reps, reps, vals, leaf);
    delete leaf;
    ++counters_.sideways_splits;
    return {parent, fuller};
  }

  // Replaces parent slots [start, start + num_buckets) - which all pointed at
  // `old` - with two data nodes holding the lower and upper halves of `vals`.
  // Returns the one holding more keys.
  DataNode* make_two_children(ModelNode* parent, int start, int num_buckets,
                              const std::vector<Value>& vals, const DataNode* old) {
    const int mid = start + num_buckets / 2;
    const int end = start + num_buckets;
    const auto dup = static_cast<uint8_t>(log2_round_down(num_buckets) - 1);
    // Partition by the parent's own routing, so that every key still reaches
    // the node that physically holds it. The parent's model is monotone in
    // the key, so one partition point splits the sorted values exactly.
    const size_t cut =
        std::partition_point(vals.begin(), vals.end(), [&](const Value& v) {
          return parent->slot_for(v.first) < mid;
        }) - vals.begin();

    const bool append_right = old->is_append_mostly_right();
    const bool append_left = old->is_append_mostly_left();
    const int right_bucket = parent->slot_for(old->max_key);
    const int left_bucket = parent->slot_for(old->min_key);
    const double insert_frac = old->frac_inserts();
    const int level = parent->level + 1;

    DataNode* lo = make_split_child(
        vals.data(), static_cast<int>(cut), level, dup, insert_frac,
        append_right && start <= right_bucket && right_bucket < mid,
        append_left && start <= left_bucket && left_bucket < mid);
    DataNode* hi = make_split_child(
        vals.data() + cut, static_cast<int>(vals.size() - cut), level, dup, insert_frac,
        append_right && mid <= right_bucket && right_bucket < end,
        append_left && mid <= left_bucket && left_bucket < end);
    for (int i = start; i < mid; ++i) parent->children[i] = lo;
    for (int i = mid; i < end; ++i) parent->children[i] = hi;
    return lo->num_keys >= hi->num_keys ? lo : hi;
  }

  DataNode* make_split_child(const Value* v, int n, int level, uint8_t dup, double insert_frac,
                             bool keep_left, bool keep_right) {
    auto* d = new DataNode(level);
    d->duplication_factor = dup;
    d->max_slots = max_data_node_slots_;
    const LinearModel m = n > 0 ? fit_data_model(v, n, params_) : LinearModel{};
    d->load_from_existing(v, n, &m, keep_left, keep_right, params_);
    DataNodeStats s;
    d->cost = expected_cost(v, n, kMinDensity, insert_frac, m, &s);
    d->expected_avg_exp_search_iterations = s.search_iterations;
    d->expected_avg_shifts = s.shifts;
    return d;
  }

  // Grows a model node's pointer array by 2^log2_factor, duplicating every
  // child pointer in place (reference AlexModelNode::expand).
  int model_node_expand(ModelNode* m, int log2_factor) {
    const int factor = 1 << log2_factor;
    const int n = m->num_children * factor;
    std::unique_ptr<Node*[]> kids(new Node*[n]());
    int cur = 0;
    while (cur < m->num_children) {
      Node* child = m->children[cur];
      const int reps = 1 << child->duplication_factor;
      for (int i = factor * cur; i < factor * (cur + reps); ++i) kids[i] = child;
      child->duplication_factor = static_cast<uint8_t>(child->duplication_factor + log2_factor);
      cur += reps;
    }
    counters_.model_node_expansion_pointers += m->num_children;
    m->children = std::move(kids);
    m->num_children = n;
    m->model.expand(factor);
    ++counters_.model_node_expansions;
    return factor;
  }

  // Grows the key domain the index covers, so out-of-domain inserts stop
  // piling into the outermost data node (reference Alex::expand_root). The
  // root's pointer array is grown if the result still fits the fanout limit,
  // otherwise a new root is created above it. The new slots get data nodes
  // built from the keys that now route out of the outermost old data node.
  void expand_root(Key key, bool expand_left) {
    if (root_->is_leaf) return;  // the root data node already takes every key
    auto* root = static_cast<ModelNode*>(root_);
    const Key domain_size = istats_.key_domain_max - istats_.key_domain_min;
    if (domain_size == 0) return;  // a one-key domain cannot be scaled

    const Key outer = expand_left ? std::min(key, min_key()) : std::max(key, max_key());
    const Key difference = expand_left ? istats_.key_domain_min - outer
                                       : outer - istats_.key_domain_max;
    // ceil(difference / domain_size) + 1, rounded up to a power of two. Capped
    // at the fanout limit: a cap that falls short just means the next batch of
    // out-of-domain inserts expands the root again.
    const double want = std::ceil(static_cast<double>(difference) /
                                  static_cast<double>(domain_size)) + 1;
    const int factor = std::max(
        2, pow2_round_up(static_cast<int>(std::min(want, static_cast<double>(max_fanout_)))));

    // New domain bound, computed in halves so that doubling cannot overflow.
    if (expand_left) {
      const Key half_expandable = istats_.key_domain_max / 2;  // minus lowest()/2 == 0
      const Key half_factor = Key(factor) / 2;
      const bool overflows = half_factor > half_expandable / domain_size;
      const Key half_expanded = overflows ? half_expandable + 1 : half_factor * domain_size;
      Key new_min = 0;
      if (half_expandable >= half_expanded) {
        new_min = istats_.key_domain_max;
        new_min -= half_expanded;
        new_min -= half_expanded;
      }
      istats_.key_domain_min = new_min;
      istats_.num_keys_at_last_left_domain_resize = num_keys_;
      istats_.num_keys_below_key_domain = 0;
    } else {
      const Key half_expandable = kEndSentinel / 2 - istats_.key_domain_min / 2;
      const Key half_factor = Key(factor) / 2;
      const bool overflows = half_factor > half_expandable / domain_size;
      const Key half_expanded = overflows ? half_expandable + 1 : half_factor * domain_size;
      Key new_max = kEndSentinel;
      if (half_expandable >= half_expanded) {
        new_max = istats_.key_domain_min;
        new_max += half_expanded;
        new_max += half_expanded;
      }
      istats_.key_domain_max = new_max;
      istats_.num_keys_at_last_right_domain_resize = num_keys_;
      istats_.num_keys_above_key_domain = 0;
    }

    DataNode* outermost = expand_left ? first_data_node() : last_data_node();
    const int old_children = root->num_children;
    int new_start = 0, new_end = 0;  // the slot range that needs new data nodes

    if (size_t(old_children) * size_t(factor) <= size_t(max_fanout_)) {
      const int new_children = old_children * factor;
      std::unique_ptr<Node*[]> kids(new Node*[new_children]());
      int copy_start = 0;
      if (expand_left) {
        copy_start = new_children - old_children;
        new_start = 0;
        new_end = copy_start;
        root->model.b += new_children - old_children;
      } else {
        copy_start = 0;
        new_start = old_children;
        new_end = new_children;
      }
      for (int i = 0; i < old_children; ++i) kids[copy_start + i] = root->children[i];
      counters_.model_node_expansion_pointers += old_children;
      root->children = std::move(kids);
      root->num_children = new_children;
      ++counters_.model_node_expansions;
    } else {
      auto* new_root = new ModelNode(root->level - 1);
      new_root->model.a = root->model.a / old_children;
      new_root->model.b = root->model.b / old_children;
      if (expand_left) new_root->model.b += factor - 1;
      new_root->num_children = factor;
      new_root->children.reset(new Node*[factor]());
      if (expand_left) {
        new_root->children[factor - 1] = root;
        new_start = 0;
      } else {
        new_root->children[0] = root;
        new_start = 1;
      }
      new_end = new_start + factor - 1;
      set_root(new_root);
      root = new_root;
    }
    ++counters_.root_expansions;

    // Each new data node covers as many slots as the pre-existing subtree
    // does, which keeps empty new nodes to a minimum.
    const int per_node = root->num_children - (new_end - new_start);
    const auto dup = static_cast<uint8_t>(log2_round_down(per_node));

    // Hand the keys that now route into the new slots over to the new nodes,
    // and rebuild the outermost node from what is left. (The reference keeps
    // that node and erases the moved range from it instead; rebuilding also
    // refits its model to the keys it still holds.)
    std::vector<Value> vals;
    outermost->extract(0, outermost->capacity, vals);
    const auto slot_of = [&](Key k) { return root->slot_for(k); };
    const int level = root->level + 1;
    for (int i = new_start; i < new_end; i += per_node) {
      const size_t lo = std::partition_point(vals.begin(), vals.end(), [&](const Value& v) {
                          return slot_of(v.first) < i;
                        }) - vals.begin();
      const size_t hi = std::partition_point(vals.begin(), vals.end(), [&](const Value& v) {
                          return slot_of(v.first) < i + per_node;
                        }) - vals.begin();
      DataNode* node = make_split_child(vals.data() + lo, static_cast<int>(hi - lo), level, dup,
                                        outermost->frac_inserts(), false, false);
      for (int j = i; j < i + per_node; ++j) root->children[j] = node;
    }
    const size_t keep_from = expand_left
                                 ? std::partition_point(vals.begin(), vals.end(),
                                                        [&](const Value& v) {
                                                          return slot_of(v.first) < new_end;
                                                        }) - vals.begin()
                                 : 0;
    const size_t keep_to = expand_left
                               ? vals.size()
                               : static_cast<size_t>(
                                     std::partition_point(vals.begin(), vals.end(),
                                                          [&](const Value& v) {
                                                            return slot_of(v.first) < new_start;
                                                          }) - vals.begin());
    const int kept = static_cast<int>(keep_to - keep_from);
    const LinearModel m = kept > 0 ? fit_data_model(vals.data() + keep_from, kept, params_)
                                   : LinearModel{};
    const double insert_frac = outermost->frac_inserts();
    outermost->load_from_existing(vals.data() + keep_from, kept, &m, false, false, params_);
    DataNodeStats s;
    outermost->cost = expected_cost(vals.data() + keep_from, kept, kMinDensity, insert_frac, m, &s);
    outermost->expected_avg_exp_search_iterations = s.search_iterations;
    outermost->expected_avg_shifts = s.shifts;
    outermost->reset_stats();
  }

  // Key domain bookkeeping for out-of-domain inserts (reference InternalStats).
  struct InternalStats {
    Key key_domain_min = kEndSentinel;
    Key key_domain_max = 0;
    long long num_keys_above_key_domain = 0;
    long long num_keys_below_key_domain = 0;
    size_t num_keys_at_last_right_domain_resize = 0;
    size_t num_keys_at_last_left_domain_resize = 0;
  };

  struct Counters {
    long long data_node_expansions = 0;
    size_t expand_and_retrains = 0;
    size_t downward_splits = 0;
    size_t sideways_splits = 0;
    size_t model_node_expansions = 0;
    size_t model_node_expansion_pointers = 0;
    size_t root_expansions = 0;
  };

  Params params_;
  int max_data_node_slots_;
  int max_fanout_;
  Node* root_ = nullptr;
  ModelNode* superroot_ = nullptr;
  size_t num_keys_ = 0;
  double total_keys_ = 0;
  InternalStats istats_;
  Counters counters_;
};

}  // namespace alex
}  // namespace cop5725
