# Friction log

Real problems we hit in other people's tools. Nothing here has been posted.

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

## 1. volesti's billiard walk is slightly biased

**Our mistake?** No. The example uses none of our code.
**Already reported?** We searched the open and closed issues and pull requests on
31 December 2026 and found nothing.

At each bounce the walk moves only 99.5% of the way to the wall before it
reflects (`dl = 0.995` in `uniform_billiard_walk.hpp`). The samples then avoid
the walls a little, so the variance comes out too small.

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
    A << 1, 0, -1, 0, 0, 1, 0, -1;  // the square [-1, 1] x [-1, 1]
    Body P(2, A, Eigen::VectorXd::Ones(4));
    P.ComputeInnerBall();
    RNG rng(2);
    rng.set_seed(1);
    Point p(2);
    BilliardWalk::Walk<Body, RNG> walk(P, p, rng);
    const int n = 5000000;
    double sum = 0;
    for (int i = 0; i < n; ++i) {
        walk.apply(P, p, 1, rng);
        sum += p.getCoefficients().squaredNorm() / 2;
    }
    std::cout << "mean of x^2: " << sum / n << " (exact: 0.333333)\n";
}
```

- **Expected:** 0.3333, with a standard error of about 0.0001.
- **Actual:** 0.3309, which is 24 standard errors too low. volesti's own
  hit-and-run gives 0.3332 on the same square.

Changing only `dl` in a copy of the header shows that it is the cause:

| dl | error in the mean of x^2, 2 dimensions | 10 dimensions |
|---|---|---|
| 0.9 | -11.8% | -4.0% |
| 0.99 | -1.5% | -0.42% |
| 0.995 (volesti) | -0.74% | -0.22% |
| 0.9995 | -0.09% | -0.04% |
| 0.999999 | -0.01% | -0.01% |

The last two rows are within 3 standard errors of zero. On our polytopes the
variances come out about 0.3% too small, so this matters for precise checks more
than for everyday use. We have not tested whether a `dl` closer to 1 causes
rounding problems elsewhere.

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
