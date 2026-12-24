# Old and new commit IDs

Before publishing, I removed some personal notes from `PLAN.md` and home folder paths from two rehearsal logs, in the whole git history. This changed the ID of every commit, because each ID depends on the content and on the commits before it. The messages, dates and authors are the same.

The commit IDs written in the run records, the plans and the commit messages are the original ones. Find one in the "Original ID" column to get the commit in this repo.

## Tags

| Tag | Original ID | New ID |
|---|---|---|
| `phase5-freeze` | `5f35d89232dc1987b86606d79cc46845d2f27d57` | `790453b25764a0f7423d44a75742c138a06c4825` |
| `phase5-bo-freeze` | `87cf6a0c3fbbd229a3c03cedf098295ea0f75b7e` | `9752858ebf658e3364dccf8d44f1236ce8310168` |

## All 66 commits, oldest first

| Date | Original ID | New ID | Message |
|---|---|---|---|
| 2026-12-18 | `d1b75cfcccc2edc9769901bc8b72e83abe9921f2` | `07109608f7ecdbfc3b784823813a3ec2d62448b6` | Phase 0: baseline testbench, surrogate loop, plan and setup notes |
| 2026-12-18 | `0728c625298fb3b36409843267655f5e2a730064` | `a684a4f7cec3d498ff1379978d7a5f813557e294` | Phase 1: full testbench in sim/ (CMRR, PSRR, noise, slew, swing, PVT, Rz, failure reasons) |
| 2026-12-18 | `4c6f20530389743e9584db33d6c80c3479cc8e4f` | `ab045c9e5ba9fe6adc86a7acab936aeccae9224f` | Phase 1: fix slew and swing tests, add bad_op status, one ngspice thread per run, tests |
| 2026-12-18 | `2c49055aad3cbbe1b40347bb98e89a2580109210` | `202aa893bcdd9819297b17ef74bc66c2bf2dc98a` | Phase 2: easy and medium spec sheets |
| 2026-12-18 | `7b10393027c573f72d81b813a12eeaa7507f4d65` | `634cb1a3346be2c1992deac66c8d7be08099c92d` | Phase 2: check_spec, format_report, conditions_for, analyses_for |
| 2026-12-18 | `86ed6eabf41ac8e87dc8872fa30b9aca50824d51` | `334b8b10cc39e1e0e669455e41ab5ce1caa1dbb9` | Phase 2: spec checker tests and setup notes |
| 2026-12-18 | `a2ca24e191e77c01476739cd45fdee54a90f98b1` | `d52e76383ed5dc355432fb92192c771da64835d0` | Phase 2: test that the known design's gain fails only at ff 125C 1.71V |
| 2026-12-18 | `c65521878c85a91e08738d587fd59e23f6ca32cf` | `ab44e81d5b6e9145fdc2b30c356be9f79576ab2c` | Docs: call PSRR 'DC PSRR (1 Hz)'; ignore surrogate/data/ |
| 2026-12-18 | `412f0e94aada933ace10d6d45f30fc8a13ac7871` | `3f33e8ca594e5cce9ef8140bdd96f020128ebca0` | Phase 3: dataset generator (train 3000 / test 1000 / worstcase 30x45, fixed seeds) |
| 2026-12-18 | `79aa14762171dad488be5807433588fd8ed36216` | `cced39cdabbb7ea32f20b494ee2d54629ec256dc` | README: surrogate dataset sizes, seeds and command |
| 2026-12-18 | `ab543289af9d37893b2729eab04d8c9bf4ef8979` | `2077a7e492e7245f608bef560b67d20a2ff01878` | README: dataset run results and note on the 13 train fails |
| 2026-12-18 | `1832338d312f9c4c6c643b703e413701440c439a` | `bc95fa909477595d89670a9023e4a1a82eb1e30a` | Phase 3: Surrogate model (GP per measurement, validity classifier, PM methods A/B) |
| 2026-12-18 | `99d5255ae32596bd9d4bfbb2097d97013ae356b1` | `7336e07e8e5905e3eccc36fe7044e1d7c7366a7c` | Phase 3: cross-validation script and surrogate tests |
| 2026-12-18 | `367e9e5f0b0d64238ce7ddd6968442e4f8a5452c` | `bab5aa1444f49c277fc0ef8738767768593d586d` | Phase 3: cross-validation results (training set only) |
| 2026-12-18 | `7443060f9d52f6520a2f7634ed1fa01d6e901552` | `8753ad19b7a8babfa47ae8534c14437f9a0abb45` | Phase 3: final model fit, gate script (not yet run), two bug fixes |
| 2026-12-18 | `9575a1b81d1c50d9f56c334dcdcdefeb9a443800` | `bcbf66723ecc3052c80bd4f757ccfe2f66ce64c8` | Phase 3 gate (surrogate part): PASS 4/4 on the one-time test set |
| 2026-12-18 | `564a666617a517cb41dda2395435e142e6e0e55c` | `75cda9eccf13449c7e9c251d89d0a896b134791d` | Phase 3 step 3.3: surrogate-only optimizer and random-search baseline (not yet run in full) |
| 2026-12-18 | `0f71dd17dc187615834d7b7aba392c0d4886ea7f` | `9a809e0b11c8f7e10ad7671fc45d4e5f26f6a4ef` | Optimizer: 'no predicted improvement' fallback, safe _append, fair reference label |
| 2026-12-18 | `15fd5253e3c2e248078cc0229ee9a5bbc3c277d7` | `6a296cf0720961da7e0835b76d7df1770f745a13` | Phase 3 step 3.3, first full run (easy sheet): results as they are, with a known bug |
| 2026-12-18 | `4282fc664219fad25f6ccdbf0047477521cea52e` | `6367a0fe76bebbcbeec430afd7b0d89ac9f42e0e` | Optimizer fix: fill every batch from one ordered list across all tiers |
| 2026-12-18 | `46d0634c4e6575b83b4e7c0195d1d9d9140f7305` | `7ea92c7496ec43be25cd0c56bbdebe3d24ef44ab` | optimize.main: a single-method rerun reloads the other method's saved runs for the summary |
| 2026-12-18 | `38d5a1091f4739f4dd7c5fcb4113ec854c4423f4` | `f0f039efd50c4d9cc8bfc0b9bcea5eba348d55b7` | Phase 3 step 3.3, second run with the fixed optimizer; README reports both runs |
| 2026-12-18 | `fc9e9d40e49f9c8871c33d4811bb4729d1e8d5f8` | `6fed33e1adc52a60374c6f3b5ad21445c5e8f1ff` | Phase 4 step 1: v2 knobs (gm/ID + L per device group) with SKY130 lookup tables |
| 2026-12-18 | `5c0e87af93248a08ce057ae54a47cfd8b659b1a5` | `2498680c55e8fb42512ccfaeac31611e813184bd` | Phase 4 step 2: go/no-go probe of the v2 knobs, verdict GO |
| 2026-12-18 | `b385e790b9bfc3c1a72ca831e1fa2edbe9d395ca` | `a64bc22e2ca912cfbd05758b5e59139a27d0e3e4` | Phase 4 plan: step 3 rules (box, headroom rule, sets, hard conditions, gates, memory) |
| 2026-12-18 | `cb9c94ea37828e703ca76f9cdab98a5746095c70` | `8730ba0d0c52517d7ad3a93c380671e9612d4ff0` | Phase 4 step 3 setup: wider v2 box, headroom rule and resumable sampler (no data yet) |
| 2026-12-18 | `8c0c99706102bc3cc772ca646576a92fd5be5585` | `202255266f84fd3b137f99d472d42a5e849c7355` | Phase 4: freeze the 5 hard conditions, hold out the finalists' family |
| 2026-12-18 | `4390e9adc67ff7c8d9a3936b13d1dd5732b5a64c` | `74b46cb002ad6f93bd53d5f3d2fe891edbe6bee1` | Phase 4 plan: float32 checks, cross-validation breakdown, near-pass runs are not training rows |
| 2026-12-18 | `d72947ea5a421af215b29f214be926b85439126b` | `5dfee1fba32288eb8b54cee558041e40e5c69dd9` | Phase 4 step 3: cross-validation, noise floor, CMRR margin and one-time gate script |
| 2026-12-18 | `ab5da187a3b5ae68448b8afc0ee74ad09dd49a62` | `5b58ef7c2a41dcc672a94090ff2e275d748e83e8` | Phase 4 step 3: one-time gate results and margin decision |
| 2026-12-19 | `8a1d6a31227bcd4eb2904d53b1d94f3a30c1598d` | `1c8e699496bf0dec40c5c0dfd9f4fa059347c389` | Phase 4: independent check of the screening margins on a fresh worst-case set |
| 2026-12-19 | `b86b3744a82a25efeb5cfb20406d7823cfc2bd77` | `391bf313ffda08b8260d93ec4914b1600c1be1fe` | Phase 4 step 4 setup: approved run budget and exact row appending for the GPs |
| 2026-12-19 | `700fb9f0520f7b3ac74b4bb8ed0bdb257b08e554` | `76c9063b394ff5e1973261ab942c113174acdb52` | Phase 4 step 4: agent with enforced limits, tested without a key or paid calls |
| 2026-12-19 | `4b57b3c7ad12fcb6b571ea05b708a6e6b1b3cdd8` | `5cb0191dded3edc60237979cc7d104a5258b2bad` | Phase 4: first paid run (Haiku, easy sheet) and measured token sizes |
| 2026-12-19 | `45801499df204f08453735ff44a30705dc3e6033` | `0648116c7da99ca8d0e77ea2430ecadd04ca7ed6` | Phase 4 gate, attempt 1: not met |
| 2026-12-19 | `8126109ef5b1d4c0ab8ee27365e03a744b832d7b` | `af19fdba5df31cea61062f3a9faad91806dfdf38` | Phase 4: tell the agent the CANNOT MEET evidence rule and the budget used |
| 2026-12-19 | `8cfe2f0c1775575784f6d2038d44325036505d5c` | `ce6eaa3627f2b4dadf1739a4ef66ec8b534a2332` | Phase 4 gate, attempt 2: met by the rule as written, with a caveat |
| 2026-12-19 | `c91ba3425260dd56b387ef07f02e8b7653b3df67` | `74aba2fcffe9c88600afe45ac38b47e9e6c34c9b` | Fix slew: a missing edge no longer passes as the other edge |
| 2026-12-19 | `019cc42aac835cf331338cdeb5b51153561f76a6` | `2250b69aa199a568f63f0d04c6ca1aa88fac4d1c` | Plan: report true gain-bandwidth and settling time in Phase 5 |
| 2026-12-19 | `7344ab47ac78b3cc96c560a264a26bc407595f78` | `f5d9fecf867eb6e7ef99b0658c2e301bebe7bf0a` | Plan: tighter CANNOT MEET rule for Phase 5 |
| 2026-12-19 | `70e6e7a1e69e613df53238f6a9a45d7b366d72db` | `563321c45e7aa49cc69487c23eafa17f3c5da725` | Redefine slew as the average 20-80% slope and refit the slew GP |
| 2026-12-19 | `367241eb4ef769510999ff217cd0a3cd053be777` | `7c1f820a69ab75262e2b45cb58978e0a2f185d48` | Plan: CANNOT MEET rule for methods without a surrogate |
| 2026-12-20 | `35fd16d251a0b29f4665b6df3195b994d20f479e` | `8071a0f8b90224f55c6375b6b23cb4890a49dcbe` | Report true gain x frequency and settling time after the verdict |
| 2026-12-20 | `8ee89b83b060782462c0e802dda2aa4f3a98825b` | `db3979556a73ba0046cd593ca4656a2af8756bda` | Save summary.json right after the verdict, before settling is measured |
| 2026-12-20 | `ba3118c697f21d3db2986e311e82223129819c17` | `db9a7a93ddfcd96ce5a828df0b1093308e4154eb` | Stricter CANNOT MEET rule with a final test by the program |
| 2026-12-20 | `e0954f80a923366c5875b6af20d6139bec07fefd` | `abcefa3c48797e45d82ab0d37db35d587db7ee4b` | Continue after the first PASS to lower power, with a pre-check and a $2 cap |
| 2026-12-20 | `ed130d72a40716df6b45c05f6536f5c85d64191a` | `68afa10f3c4d65064a18cb3c30409c0feefc9b3e` | Raise full checks to 10 for --continue runs and freeze all caps |
| 2026-12-20 | `907e3df93169716c97e1f8b042a16866bd32fd9d` | `5d5ed1e1a4d222a38f7ad386ae4e049822b4aebe` | Fix the prompt's M5 sentence, stop refusing replies without a reason, freeze the protocol and hand recipe |
| 2026-12-20 | `8bf1e16c98be34e2bbe0b8529ca795e339dc549e` | `a232a95ae4fe36d56762be3849e9e0620bb732d1` | Add the agent without the surrogate tool, and record the seed-61 trials |
| 2026-12-20 | `b54234838a898e296ef4e63fad7cc702f7756139` | `043d09247100167cd48e387cc87d9f83d2060b62` | Record the no-surrogate seed-61 trial |
| 2026-12-20 | `6c89888ed8d3b5444ee8c9b643b8a33e28728b53` | `573f2c2bf172c6301d99d524f20c834477402a68` | Add random search on the 12 knobs; move end-of-run code to bench/record.py |
| 2026-12-20 | `64928dffaa4be347d8b95e9b1c74c8b6c50eb2d2` | `b6106ae1af0e28d46d283daa77e17d6a6d44ea60` | Add the textbook gm/ID recipe as a Phase 5 method |
| 2026-12-20 | `8d57f6129abcb3cd0eea02909a6268176dc8e413` | `d5fa81c76a2d6fe3ff9f260226cfbc282fc877a8` | Fix the recipe's too-wide check and record both rehearsals |
| 2026-12-20 | `d355caf434d2e67afddd8e2a8c3ca884095e13ab` | `1074b0ca0e3bf37b841f4b3ef89368e3124ab219` | Add the Phase 5 runner, lock, run stamp and results table |
| 2026-12-20 | `1f64551806547648c11b7066fed9e811bfc83b58` | `77e32fc2bef949a87b08ab9737ee55e7cfe25830` | Add the free rehearsal driver for the Phase 5 runner |
| 2026-12-22 | `1efd19076d125c7c69dc26c57f65da9afa12c8ec` | `ed1b8f5e40292dc9fc0775cf4671d1275ecf4d26` | Pre-freeze: code fingerprint, stamp at start, crash-safe PASS, lock fixes |
| 2026-12-22 | `5f35d89232dc1987b86606d79cc46845d2f27d57` | `790453b25764a0f7423d44a75742c138a06c4825` | Freeze the Phase 5 benchmark code |
| 2026-12-22 | `74523f8973510e266147595ba2be77c52609df0e` | `d449abe4843381be82dee502e1b7e8d2f5a9ac76` | Add SCBO (BoTorch) as an extra Phase 5 method, with tests and plan |
| 2026-12-22 | `4afc005b6d59db5c14ef790949092fa2e68e2f4c` | `9aae26134cac11aa4ae026b7978d655e9da82bf3` | Correct the BO timeline and test a restart that ends a group |
| 2026-12-22 | `01ee7c06606868af80dffd5f463eddb36ceb28d8` | `779d7a5017d2c7529e7970a5a296fe19960c5aba` | Add the seed-71 BO rehearsal results (refit level A) |
| 2026-12-22 | `121ee461a335490bca5a7f0706b1bdba31d4fc60` | `53bbd53c3029674ec5c81a4bb34a6aa7b100d2ae` | Refit after any full check that breaks a design; test the replay log and surrogate use |
| 2026-12-23 | `87cf6a0c3fbbd229a3c03cedf098295ea0f75b7e` | `9752858ebf658e3364dccf8d44f1236ce8310168` | Freeze the BO method at refit level A |
| 2026-12-23 | `1c7a7e107b1941cc6527fa3e0eabc5b4d934e055` | `0281e722ac0287f2cc9e6282458a5f870b3ddce7` | Add the raw results of the 69 Phase 5 runs and the 20 BO runs |
| 2026-12-23 | `910cf440ba933f11b51a2836b11f43931687abca` | `bcbab3259b7a476eabc3df0e62d19c9fb2833672` | Add the combined table of all 89 runs, with BO against each method |
| 2026-12-23 | `9be419e12c7d7251a87883e26903b5395d11facc` | `1c4a94594fa599f4785a2577e1e2cf7341c17fc9` | Add an exploratory check of the surrogate's predictions in Phase 5 |
| 2026-12-24 | `0a338e4a7305e87427bde53f5367a11442230c26` | `2e119d5b69a956b0379229f4f5d008a6578fc9f4` | Rewrite the README as the project write-up, with a results chart |
