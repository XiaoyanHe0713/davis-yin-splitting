"""Exploratory second factor for the fixed-map pilot at n=2048.

Compare ending Anderson mixing after 48 or 512 rounds per model. The
certificate and cap stay fixed. Additional fits and FFTs remain unpriced.
"""
from curvature_path import HERE, SAVED, N, P, diagnose, np, run, csv

def main():
    with (HERE / "curvature_path.csv").open(newline="") as f:
        baseline = {(int(r["seed"]), r["rule"], int(r["budget"])):r for r in csv.DictReader(f)}
    rows = []
    for seed in (11,22,33):
        path = SAVED / "starts" / f"{N}_{seed}.bin"
        x = np.fromfile(path,dtype="<f8").reshape(N,P,order="F")
        expected = diagnose(x)
        for rule in ("current","curvature"):
            for window in (48,512):
                # The first accepted step is earlier than either cutoff.
                first = expected["first_"+rule]
                assert first < 48
                outcomes, _ = run(x.copy(order="F"),rule,seed,first,window=window)
                for row in outcomes:
                    if window == 48:
                        old = baseline[seed,rule,row["budget"]]
                        for key in ("accepted_steps","objective","stationarity","maps_used"):
                            assert np.isclose(float(old[key]),row[key],atol=1e-10,rtol=1e-10)
                    rows.append(dict(window=window,**row))
    with (HERE / "mix_window.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

if __name__ == "__main__":
    main()
