"""Post-confirmation stress checks. Never change a design using these outputs."""
from run import LARGE, replace, runall, save, OUT, asdict, pp

def main():
    OUT.mkdir(exist_ok=True)
    cases=[
        ("plus_L2",replace(LARGE,dc=.00075)),
        ("minus_L2",replace(LARGE,dc=-.00075)),
        ("edge_shared",replace(LARGE,rho=.5,carry=.8,sigma=9.9)),
        ("fast_walk",replace(LARGE,q=.10)),
        ("fast_walk_200",replace(LARGE,q=.10,cycles=200)),
        ("fast_walk_edge_200",replace(LARGE,q=.10,cycles=200,sigma=9.9)),
        ("reset_weak",replace(LARGE,carry=.95)),
        ("no_sharing",replace(LARGE,rho=0.)),
        ("edge_moment",replace(LARGE,moment=True,sigma=9.9))
    ]
    tasks=[(tag,x,36000,953100+i,len(cases)) for i,(tag,x) in enumerate(cases)]
    pp.write_json(OUT/"challenge_design.json",
                  [dict(label=tag,**asdict(x),threshold=x.threshold,reps=n,seed=seed,family=f)
                   for tag,x,n,seed,f in tasks])
    save("challenge.csv",runall(tasks,3))

if __name__=="__main__":
    main()
