use wasserstein_agents::*;

/// Optimal values for squared Euclidean costs, equal to the best of all basic
/// solutions enumerated in exact fractions.
#[test]
fn w2_matches_scipy_linprog() {
    let cases = [
        (
            vec![vec![16.0, 1.0], vec![3.0, 4.0], vec![3.0, 16.0]],
            vec![0.2727272727272727, 0.18181818181818182, 0.5454545454545454],
            vec![
                vec![17.0, 11.0],
                vec![0.0, 1.0],
                vec![6.0, 8.0],
                vec![12.0, 9.0],
            ],
            vec![
                0.5,
                0.08333333333333333,
                0.08333333333333333,
                0.3333333333333333,
            ],
            11.15014607867348,
        ),
        (
            vec![
                vec![7.0, 17.0],
                vec![10.0, 8.0],
                vec![8.0, 13.0],
                vec![11.0, 3.0],
                vec![14.0, 15.0],
            ],
            vec![
                0.047619047619047616,
                0.047619047619047616,
                0.38095238095238093,
                0.38095238095238093,
                0.14285714285714285,
            ],
            vec![
                vec![19.0, 15.0],
                vec![5.0, 6.0],
                vec![12.0, 13.0],
                vec![13.0, 17.0],
                vec![5.0, 18.0],
            ],
            vec![0.1, 0.15, 0.05, 0.4, 0.3],
            8.238989767013452,
        ),
        (
            vec![
                vec![11.0, 4.0],
                vec![9.0, 3.0],
                vec![15.0, 9.0],
                vec![0.0, 5.0],
                vec![14.0, 10.0],
                vec![7.0, 5.0],
            ],
            vec![
                0.09090909090909091,
                0.22727272727272727,
                0.2727272727272727,
                0.09090909090909091,
                0.13636363636363635,
                0.18181818181818182,
            ],
            vec![vec![1.0, 12.0], vec![13.0, 10.0], vec![18.0, 18.0]],
            vec![0.4, 0.2, 0.4],
            9.125389157330622,
        ),
    ];
    for (x, a, y, b, want) in cases {
        let p = AgentDistribution::weighted(x, a);
        let q = AgentDistribution::weighted(y, b);
        let got = p.wasserstein_distance(&q).unwrap();
        assert!((got - want).abs() < 1e-9, "{got} != {want}");
    }
}

#[test]
fn far_apart_points_have_their_true_distance() {
    let p = AgentDistribution::uniform(vec![vec![0.0]]);
    let q = AgentDistribution::uniform(vec![vec![10.0]]);
    assert!((p.wasserstein_distance(&q).unwrap() - 10.0).abs() < 1e-9);
}

fn best(cost: &[Vec<f64>], row: usize, used: &mut [bool]) -> f64 {
    if row == cost.len() {
        return 0.0;
    }
    let mut out = f64::INFINITY;
    for j in 0..used.len() {
        if !used[j] {
            used[j] = true;
            out = out.min(cost[row][j] + best(cost, row + 1, used));
            used[j] = false;
        }
    }
    out
}

#[test]
fn equal_weights_match_brute_force_assignment() {
    let mut s = 5u64;
    let mut draw = move |n: u64| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        (s >> 33) % n
    };
    for _ in 0..300 {
        let n = 1 + draw(6) as usize;
        let cost: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..n).map(|_| draw(50) as f64).collect())
            .collect();
        let w = vec![1.0 / n as f64; n];
        let got = OptimalTransport::wasserstein_1(&cost, &w, &w).unwrap();
        let want = best(&cost, 0, &mut vec![false; n]) / n as f64;
        assert!((got - want).abs() < 1e-9, "{cost:?}: {got} != {want}");
    }
}

fn grid(n: usize) -> Vec<Vec<f64>> {
    (0..n)
        .map(|i| (0..n).map(|j| (i as f64 - j as f64).powi(2)).collect())
        .collect()
}

#[test]
fn barycenter_of_two_points_is_between_them() {
    let cost = grid(3);
    let (a, b) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
    let d = [(&a[..], &cost[..]), (&b[..], &cost[..])];
    let bary = OptimalTransport::barycenter(&d, &[0.5, 0.5], 1000, 0.05).unwrap();
    assert!(bary[1] > 0.99, "{bary:?}");
}

/// Reference: iterative Bregman projections written in numpy, regularization 1.
#[test]
fn barycenter_matches_reference() {
    let cost = grid(5);
    let a = [0.5, 0.3, 0.1, 0.05, 0.05];
    let b = [0.05, 0.05, 0.1, 0.3, 0.5];
    let c = [0.1, 0.2, 0.4, 0.2, 0.1];
    let d = [
        (&a[..], &cost[..]),
        (&b[..], &cost[..]),
        (&c[..], &cost[..]),
    ];
    let got = OptimalTransport::barycenter(&d, &[0.5, 0.25, 0.25], 20000, 1.0).unwrap();
    let want = [
        0.1498627701951414,
        0.29722173660922707,
        0.30542536027032374,
        0.1663364406660879,
        0.08115369225921991,
    ];
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-7, "{got:?}");
    }
}

#[test]
fn sinkhorn_meets_its_marginals_on_large_costs() {
    let cost = vec![vec![100.0, 400.0], vec![400.0, 100.0]];
    let w = [0.5, 0.5];
    let plan = SinkhornSolver::new(0.01).solve(&cost, &w, &w).unwrap();
    assert!(
        (plan[0][0] - 0.5).abs() < 1e-7 && plan[0][1] < 1e-7,
        "{plan:?}"
    );
}

#[test]
fn impossible_input_is_an_error() {
    let cost = vec![vec![0.0]];
    assert!(OptimalTransport::wasserstein_1(&cost, &[1.0], &[2.0]).is_err());
    assert!(OptimalTransport::wasserstein_1(&cost, &[f64::NAN], &[1.0]).is_err());
    assert!(OptimalTransport::wasserstein_1(&cost, &[1.0, 1.0], &[2.0]).is_err());
    let empty = AgentDistribution::uniform(vec![]);
    assert!(empty.wasserstein_distance(&empty).is_err());
}

#[test]
fn mean_divides_by_the_total_weight() {
    let p = AgentDistribution::weighted(vec![vec![2.0], vec![4.0]], vec![3.0, 3.0]);
    assert!((p.mean().unwrap()[0] - 3.0).abs() < 1e-12);
}

#[test]
fn gradient_flow_to_origin_keeps_the_weights() {
    let p = AgentDistribution::weighted(vec![vec![0.1], vec![0.2]], vec![0.9, 0.1]);
    let steps = JKOScheme::new(0.5, 3).flow_to_origin(&p).unwrap();
    assert_eq!(steps[3].weights, vec![0.9, 0.1]);
}

/// Whole-number weights are units of mass, so the best plan is the best
/// assignment of units, found by trying every one. Costs may be negative.
#[test]
fn unequal_weights_match_brute_force_on_units() {
    let mut s = 9u64;
    let mut draw = move |n: u64| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        (s >> 33) % n
    };
    for _ in 0..1000 {
        let units = 1 + draw(6) as usize;
        let split = |draw: &mut dyn FnMut(u64) -> u64| {
            let mut w = vec![0usize; 1 + draw(4) as usize];
            for _ in 0..units {
                let k = draw(w.len() as u64) as usize;
                w[k] += 1;
            }
            w
        };
        let (a, b) = (split(&mut draw), split(&mut draw));
        let cost: Vec<Vec<f64>> = a
            .iter()
            .map(|_| b.iter().map(|_| draw(41) as f64 - 20.0).collect())
            .collect();
        let owners = |w: &[usize]| -> Vec<usize> {
            (0..w.len())
                .flat_map(|i| std::iter::repeat(i).take(w[i]))
                .collect()
        };
        let (from, to) = (owners(&a), owners(&b));
        let unit: Vec<Vec<f64>> = from
            .iter()
            .map(|&i| to.iter().map(|&j| cost[i][j]).collect())
            .collect();
        let mass = |w: &[usize]| w.iter().map(|&x| x as f64).collect::<Vec<_>>();
        let got = OptimalTransport::wasserstein_1(&cost, &mass(&a), &mass(&b)).unwrap();
        let want = best(&unit, 0, &mut vec![false; units]);
        assert!(
            (got - want).abs() < 1e-9,
            "{cost:?} {a:?} {b:?}: {got} != {want}"
        );
    }
}
