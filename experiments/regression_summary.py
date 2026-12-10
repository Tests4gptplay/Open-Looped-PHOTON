"""Summarize the locked training runs and reject mismatched pairs."""
import json
from pathlib import Path
from statistics import mean


def read(n):
    return json.loads(Path(n+".json").read_text())


def main():
    books={}
    for book in ("alice","oz"):
        pairs=[]
        for seed in (7407,7417,7433):
            a,b=(read(f"book-{book}-{mode}-{seed}") for mode in ("native","write"))
            assert all(a[k]==b[k] for k in ("init_sha256","batch_sha256","steps","params"))
            assert a["steps"]==400 and a["params"]==12373 and a["final"]["count"]==b["final"]["count"]==2048
            assert all(x["contract"]["max_future_leak"]==x["contract"]["greedy_replay_max"]==0 for x in (a,b))
            pairs.append(dict(seed=seed,native=a["final"],write=b["final"],
                              delta=b["final"]["ce"]-a["final"]["ce"],
                              native_phases=[p["ce"] for p in a["phases"]],
                              write_phases=[p["ce"] for p in b["phases"]]))
        books[book]=dict(pairs=pairs,mean_native_ce=mean(p["native"]["ce"] for p in pairs),
                         mean_write_ce=mean(p["write"]["ce"] for p in pairs),
                         mean_native_accuracy=mean(p["native"]["acc"] for p in pairs),
                         mean_write_accuracy=mean(p["write"]["acc"] for p in pairs),
                         phase_delta=[mean(p["write_phases"][i]-p["native_phases"][i] for p in pairs) for i in range(4)])
    bind={}
    for task in ("single","double"):
        bind[task]={}
        for mode in ("legacy","native","write","reader"):
            a=read(f"bind-{task}-{mode}")["after"]
            if task=="single":
                n=a["contexts"]
                basic=dict(n=n,exact=a["exact"],swapped=a["swapped_exact"],paired=a["exact_both"])
            else:
                n=a["prompts"]
                basic=dict(n=n,exact=round(n*a["full_exact"]),swapped_value=round(n*a["swapped_value_accuracy"]),
                           paired=round(n*a["exact_both_original_and_swapped"]),both_questions=round(n*a["both_queries_exact"]/2))
            if mode!="legacy":
                basic.update(longer_16_exact=a["longer_16_exact"],cache_interventions=a["cache_interventions"])
            bind[task][mode]=basic
    print(json.dumps(dict(books=books,binding=bind),indent=2))


if __name__=="__main__":
    main()
