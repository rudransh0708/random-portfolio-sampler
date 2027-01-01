# Friction log

Real problems we hit in other people's tools. Entry 1 is reported as volesti issue #577
(not confirmed). The others have not been posted.

Setup for every entry: volesti commit 4694317 (25 December 2026), Eigen 3.4.0,
Boost 1.84.0, Spectra 1.1.0, Apple clang 21.0.0, macOS 26.5.1, Apple M5.

To run an example, save it as `example.cpp` after building with
`-DWITH_VOLESTI=ON`, then:

```
D=build/_deps
clang++ -std=c++17 -O3 -DNDEBUG -DDISABLE_HIGHS -DDISABLE_NLP_ORACLES \
  -isystem $D/eigen-src -isystem $D/volesti-src/include -isystem $D/volesti-src/external \
  -isystem $D/boost-src -isystem $D/spectra-src/include example.cpp -o example
./example
```

## 1. volesti's billiard walks are slightly biased

**Our mistake?** We don't think so. The example uses none of our code, and a
billiard walk written from scratch in Python gives the same error.
**Already reported?** We searched issues and pull requests on 31 December 2026
for "billiard", "dl", "bias" and "reflection" and found no report. In the review
of pull request #55 someone asked whether 0.995 is there for robustness; the
reply did not say.

At each bounce the walk moves only 99.5% of the way to the wall before it turns
round (`dl = 0.995`). Say the wall is D away and the walk has T left to travel.
It should end T - D from the wall, but it ends T - 0.99 D from it. So every
bounce squeezes the points together by about 1%, and they no longer spread
evenly: too few land close to the walls.

The same constant is in the plain, accelerated, sparse, parallel and Gaussian
billiard walks and in the leapfrog solvers. We tested the plain walk and the
accelerated walk (dense and sparse matrices). The example uses the accelerated
one, because a maintainer calls the plain one redundant in issue #266.

```cpp
// Uniform points on the square [-1, 1]^2 must have a mean x^2 of 1/3.
#include <cmath>
#include <iostream>
#include <Eigen/Eigen>
#include <boost/random.hpp>
#include "cartesian_geom/cartesian_kernel.h"
#include "convex_bodies/hpolytope.h"
#include "generators/boost_random_number_generator.hpp"
#include "random_walks/uniform_accelerated_billiard_walk.hpp"

int main() {
    using Point = Cartesian<double>::Point;
    using Body = HPolytope<Point>;
    using RNG = BoostRandomNumberGenerator<boost::mt19937, double>;
    Eigen::MatrixXd A(4, 2);
    A << 1, 0, -1, 0, 0, 1, 0, -1;
    Body P(2, A, Eigen::VectorXd::Ones(4));
    P.ComputeInnerBall();
    RNG rng(2);
    rng.set_seed(1);
    Point p(2);
    AcceleratedBilliardWalk::Walk<Body, RNG> walk(P, p, rng);
    const int batches = 100, size = 50000;  // long batches allow for autocorrelation
    double sum = 0, squares = 0;
    for (int k = 0; k < batches; ++k) {
        double mean = 0;
        for (int i = 0; i < size; ++i) {
            walk.apply(P, p, 1, rng);
            mean += p.getCoefficients().squaredNorm() / 2 / size;
        }
        sum += mean;
        squares += mean * mean;
    }
    const double mean = sum / batches;
    const double error = std::sqrt((squares / batches - mean * mean) / (batches - 1));
    std::cout << "mean x^2 " << mean << " +- " << error << ", exact 0.333333, off by "
              << (mean - 1.0 / 3) / error << " standard errors\n";
}
```

- **Expected:** 0.3333, within a few standard errors.
- **Actual:** 0.3308 +- 0.0001, which is 23 standard errors too low.

**Size of the bias** (accelerated walk, dense, default path length). "Near a
wall" means within 1% of the half-width for cubes, and within 0.1 percentage
points of a rule for the funds.

| Shape | Error in the mean square | Points near a wall |
|---|---|---|
| Square (2 dimensions) | -0.75% | -26.6% |
| Cube, 5 dimensions | -0.36% | -14.8% |
| Cube, 10 dimensions | -0.19% | -9.0% |
| Cube, 50 dimensions | -0.04% | -2.0% |
| 11 funds (10 dimensions) | -0.23% | -9.4% |

volesti's hit-and-run, measured the same way on the first three cubes and the
funds, is within 2 standard errors of the exact answer everywhere.

**Changing only `dl`** (11 funds; "twin" means every rule is written twice):

| dl | Points near a wall | Sparse matrix: failed steps | Twin rules, dense: points outside |
|---|---|---|---|
| 0.995 (volesti) | -9.4% | 0% | 0 |
| 0.9995 | about -0.9% | 0% | 0 |
| 0.999999 | none seen | 0.9%, and biased the other way | 0 |
| 1 | none seen | 89% | all |

So the margin does protect something. At exactly 1, the dense walk can hit the
twin of the wall it just left and escape. In the sparse walk, walls closer than
1e-10 count as touching, so the walk hits the same wall again and again.

**A fix that worked in all our tests:** move the full distance to the wall, and
treat a wall as ahead only if the walk is moving towards it (`Av > 0`), with a
negative distance counted as zero. It showed no bias, no points outside and no
extra failed steps, dense or sparse, and was no slower. It changes `hpolytope.h`
and the sparse walk's heap, so it is a bigger change than editing `dl`.

**Not tested:** the parallel and Gaussian walks, the leapfrog solvers, polytopes
that are not given by inequalities, and any effect on volesti's volume estimates.

## 2. volesti's billiard walk leaves thin polytopes when the path is long

**Our mistake?** No.
**Already reported?** Yes, with a fix: open pull request #552.

If one step needs too many bounces, the walk returns to where the step began but
keeps its old cached distances, so later steps measure from the wrong place. We
only see this when we set a long path. With volesti's default length, none of our
runs left the polytope.

```cpp
#include <iostream>
#include <Eigen/Eigen>
#include <boost/random.hpp>
#include "cartesian_geom/cartesian_kernel.h"
#include "convex_bodies/hpolytope.h"
#include "generators/boost_random_number_generator.hpp"
#include "random_walks/uniform_billiard_walk.hpp"

int main() {
    using Point = Cartesian<double>::Point;
    using Body = HPolytope<Point>;
    using RNG = BoostRandomNumberGenerator<boost::mt19937, double>;
    Eigen::MatrixXd A(4, 2);
    A << 1, 0, -1, 0, 0, 1, 0, -1;
    Eigen::VectorXd b(4);
    b << 1, 1, 0.001, 0.001;  // a box 2 long and 0.002 wide
    Body P(2, A, b);
    P.ComputeInnerBall();
    RNG rng(2);
    rng.set_seed(1);
    Point p(2);
    BilliardWalk::Walk<Body, RNG> walk(P, p, rng, BilliardWalk::parameters(2.0, true));
    int outside = 0;
    for (int i = 0; i < 20000; ++i) {
        walk.apply(P, p, 1, rng);
        outside += (A * p.getCoefficients() - b).maxCoeff() > 1e-9;
    }
    std::cout << outside << " of 20000 points outside\n";
}
```

- **Expected:** 0 points outside.
- **Actual:** 19830 of 20000.

## 3. volesti's rounding crashes in 2 dimensions

**Our mistake?** No, but it does not affect our results, which all use 9 or more
dimensions.
**Already reported?** Yes: issue #325 and open pull request #566.

```cpp
#include <iostream>
#include <Eigen/Eigen>
#include <boost/random.hpp>
#include "cartesian_geom/cartesian_kernel.h"
#include "convex_bodies/hpolytope.h"
#include "preprocess/inscribed_ellipsoid_rounding.hpp"

int main() {
    using Point = Cartesian<double>::Point;
    Eigen::MatrixXd A(4, 2);
    A << 1, 0, -1, 0, 0, 1, 0, -1;
    Eigen::VectorXd b(4);
    b << 1, 1, 0.1, 0.1;
    HPolytope<Point> P(2, A, b);
    inscribed_ellipsoid_rounding<Eigen::MatrixXd, Eigen::VectorXd, double>(P, Point(2));
    std::cout << "rounded\n";
}
```

- **Expected:** prints "rounded".
- **Actual:** stops with `nev must satisfy 1 <= nev <= n - 1`.
