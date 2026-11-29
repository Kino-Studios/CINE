#ifndef EGO_PLANNER_ARC_LENGTH_RESAMPLING_H_
#define EGO_PLANNER_ARC_LENGTH_RESAMPLING_H_

#include <cmath>
#include <cstddef>
#include <vector>

#include <Eigen/Eigen>

namespace ego_planner
{

// CINE: upstream resampled the rest of the previous trajectory in a do-while that shrank the
// spacing until at least 7 points came out. When the remaining arc had zero or non-finite
// length, or fewer than two samples (where `size() - 2` wrapped around), no spacing could ever
// produce 7 points, so the loop spun forever inside the planner's only callback group and froze
// the whole node. This version rejects such arcs and caps the number of shrink passes; a false
// return lets the caller fall back to a polynomial initial path.
inline bool resampleByArcLength(const std::vector<double> &pseudo_arc_length,
                                const std::vector<Eigen::Vector3d> &segment_point,
                                const Eigen::Vector3d &end_pt, double control_point_distance,
                                std::vector<Eigen::Vector3d> &point_set)
{
  constexpr std::size_t kMinPoints = 7;
  constexpr int kMaxShrinkPasses = 20;

  point_set.clear();
  if (pseudo_arc_length.size() < 2 || segment_point.size() != pseudo_arc_length.size())
    return false;
  if (!std::isfinite(pseudo_arc_length.back()) || pseudo_arc_length.back() <= 0.0)
    return false;
  if (!std::isfinite(control_point_distance) || control_point_distance <= 0.0)
    return false;

  double spacing = control_point_distance * 1.5;
  for (int pass = 0; pass < kMaxShrinkPasses; ++pass)
  {
    spacing /= 1.5;
    point_set.clear();
    double sample_length = 0.0;
    std::size_t id = 0;
    while (id + 1 < pseudo_arc_length.size() && sample_length <= pseudo_arc_length.back())
    {
      const double segment_begin = pseudo_arc_length[id];
      const double segment_end = pseudo_arc_length[id + 1];
      if (sample_length >= segment_begin && sample_length < segment_end)
      {
        const double segment_length = segment_end - segment_begin;
        point_set.push_back((sample_length - segment_begin) / segment_length * segment_point[id + 1] +
                            (segment_end - sample_length) / segment_length * segment_point[id]);
        sample_length += spacing;
      }
      else
      {
        id++;
      }
    }
    point_set.push_back(end_pt);

    if (point_set.size() >= kMinPoints)
      return true;
  }

  return false;
}

}  // namespace ego_planner

#endif  // EGO_PLANNER_ARC_LENGTH_RESAMPLING_H_
