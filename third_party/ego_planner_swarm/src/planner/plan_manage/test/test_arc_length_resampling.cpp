#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Eigen>

#include "ego_planner/arc_length_resampling.h"

namespace
{

using ego_planner::resampleByArcLength;

const Eigen::Vector3d kEnd(2.0, 0.0, 2.0);
constexpr double kControlPointDistance = 0.4;

TEST(ArcLengthResampling, SamplesAStraightArcAndEndsAtTheTarget)
{
  const std::vector<double> arc = {0.0, 0.5, 1.0, 1.5};
  const std::vector<Eigen::Vector3d> points = {
      Eigen::Vector3d(0.0, 0.0, 2.0), Eigen::Vector3d(0.5, 0.0, 2.0),
      Eigen::Vector3d(1.0, 0.0, 2.0), Eigen::Vector3d(1.5, 0.0, 2.0)};
  std::vector<Eigen::Vector3d> point_set;

  ASSERT_TRUE(resampleByArcLength(arc, points, kEnd, kControlPointDistance, point_set));

  EXPECT_GE(point_set.size(), 7u);
  EXPECT_TRUE(point_set.back().isApprox(kEnd));
}

TEST(ArcLengthResampling, RejectsAnArcOfZeroLengthInsteadOfLoopingForever)
{
  const std::vector<double> arc = {0.0, 0.0, 0.0};
  const std::vector<Eigen::Vector3d> points(3, Eigen::Vector3d(1.0, 1.0, 2.0));
  std::vector<Eigen::Vector3d> point_set;

  EXPECT_FALSE(resampleByArcLength(arc, points, kEnd, kControlPointDistance, point_set));
}

TEST(ArcLengthResampling, RejectsAnArcOfNonFiniteLength)
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<double> arc = {0.0, nan};
  const std::vector<Eigen::Vector3d> points(2, Eigen::Vector3d(1.0, 1.0, 2.0));
  std::vector<Eigen::Vector3d> point_set;

  EXPECT_FALSE(resampleByArcLength(arc, points, kEnd, kControlPointDistance, point_set));
}

TEST(ArcLengthResampling, RejectsASingleSample)
{
  const std::vector<double> arc = {0.0};
  const std::vector<Eigen::Vector3d> points = {Eigen::Vector3d(1.0, 1.0, 2.0)};
  std::vector<Eigen::Vector3d> point_set;

  EXPECT_FALSE(resampleByArcLength(arc, points, kEnd, kControlPointDistance, point_set));
}

TEST(ArcLengthResampling, GivesUpOnAnArcTooShortForSevenPoints)
{
  const std::vector<double> arc = {0.0, 1e-9};
  const std::vector<Eigen::Vector3d> points = {
      Eigen::Vector3d(1.0, 1.0, 2.0), Eigen::Vector3d(1.0 + 1e-9, 1.0, 2.0)};
  std::vector<Eigen::Vector3d> point_set;

  EXPECT_FALSE(resampleByArcLength(arc, points, kEnd, kControlPointDistance, point_set));
}

}  // namespace
