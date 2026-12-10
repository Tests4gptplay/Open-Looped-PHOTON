# Compositional literal recovery on frozen C

[Protocol](C_LITERAL_TRANSFER_PROTOCOL.md). Neither capacity passes the known-address gate. The research task predicts four lower-case characters, not ordinary prose. The writer (43,001 parameters) did not change; this round increased the decoder from 31,330 to 175,138 parameters. All ordered fit rows/indices, held fixture hashes, and the writer hash agree between arms.

| Carrier book | Held names | Small original / single-edit pair | Wide original / single-edit pair | Wide independent-name pair | Wide irrelevant-edit preservation | Wide wrong address / zero KV |
|---|---|---:|---:|---:|---:|---:|
| The Prince | real | 9.0% / 3.5% | 17.9% / 8.7% | 4.0% | 100.0% | 0.0% / 0.0% |
| The Prince | pseudo | 5.6% / 1.9% | 17.2% / 6.2% | 2.1% | 100.0% | 0.0% / 0.0% |
| Thus Spake Zarathustra | real | 10.1% / 1.9% | 19.8% / 8.7% | 6.2% | 100.0% | 0.0% / 0.0% |
| Thus Spake Zarathustra | pseudo | 6.4% / 1.7% | 15.3% / 6.4% | 1.6% | 100.0% | 0.0% / 0.0% |
Values are means over the same three seeds, 192 families per book/stratum. The observed gains are for this decoder and task, not an estimate of the writer's information-theoretic limit. Wrong-address and zero-KV controls test shortcuts; the correct address is given to the measured reader, so this is not a live routing score.

A separate [width-2 vs width-4 C writer experiment](C_BACKBONE_SCALE_PROTOCOL.md) was triggered, without replacing any existing version. The [upstream comparison plan](OPENPHOTON_COMPARISON_PLAN.md) keeps these reconstruction metrics separate from common-tokenizer language quality and live inference.

### Artifacts

- Both summaries regenerate from archived per-row strings using `kv_c_literal_transfer_summary.py`. Raw rows and the native cache contract are in [results/c-literal-capacity](../results/c-literal-capacity).
- Experimental decoder checkpoint SHA-256:
  - `small-10103.pt`: `d0abdbf75bb52c004982725de37e563dee012b9001f50d68a504f0aebd384203`
  - `small-10139.pt`: `58cd809429e3387979193ca871ca9cb04e3f526307daecc04319b417b267b27b`
  - `small-10163.pt`: `34234b8b5e5dfdf9d3295112cf0d2b97f64c0eee63ce0c9fcec9bd4cc7c6e142`
  - `wide-10103.pt`: `dcab078a85eb57f02bbdd99cbaec1476c92749d76b52da8d715c418f7a807f69`
  - `wide-10139.pt`: `d4fafb271b9d5c2f901c416fb6eafb7fae023b0e557906e9e785fe385cd30b07`
  - `wide-10163.pt`: `971925307cacaed7a09ff4cfbe56fb4df61918658a3b82cf99477b0937958cbb`
