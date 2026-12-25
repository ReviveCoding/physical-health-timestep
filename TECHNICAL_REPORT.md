# Separating the health clock from the remaining-life target

Technical report · physical-health-timestep

The C-MAPSS comparison changes the time input, the training target and the evaluation target separately. A large gain after capping remaining useful life (RUL) can otherwise be mistaken for evidence that a learned clock improved the sensor representation.

## From a complete run to an observed prefix

F learns recorded cycle from sensors, settings and known RUL on the longest-running 40% of training engines. Its endpoint estimate anchors the aligned history for each training unit. G estimates the aligned time from observed inputs. H predicts RUL using the condition-specific inputs. A test engine supplies observations only through its cutoff. Its true endpoint RUL is reserved for scoring.

The comparison uses 30 seeds from 7 through 36, 360 epochs per stage and a common H architecture with a 35-unit unidirectional LSTM, 50-unit linear layer and dropout 0.5. Each engine contributes one endpoint. Average predictions across models before computing the root mean squared endpoint error. Averaging model RMSEs would give a different quantity.

## Matched 120-cycle evaluation

H trains against a 120-cycle cap in every row. The two PHT rows differ only in the RUL target supplied to the reference clock.

| Time input | FD001 | FD002 | FD003 | FD004 |
| --- | ---: | ---: | ---: | ---: |
| Sensors and settings alone | 9.919 | 10.806 | 8.636 | 13.821 |
| Recorded cycle | 9.855 | 10.520 | 8.548 | 13.409 |
| PHT, uncapped F | 9.604 | 11.045 | 9.721 | 14.435 |
| PHT, capped F | 9.591 | 11.375 | 9.401 | 14.324 |

PHT has the smallest error on FD001. Recorded cycle leads the other three subsets. With evaluation fixed at 120, capping H alone lowered PHT error by 8.87 to 24.16 cycles across subsets. The additional F cap changed error by at most 0.33 cycles in absolute value. FD002 replication preserved the ordering of recorded cycle (10.618) and capped-F PHT (11.318).

## Reproduction and selection

Run `python comparison_results/verify_results.py` to recompute 156 scores from stored predictions. The separate ten-model reference-fraction sweep chose fractions after inspecting test scores. Its minima describe the explored configurations and should remain separate from the fixed-fraction comparison.

## Source record

- [Project documentation at 5441ffe13](https://github.com/ReviveCoding/physical-health-timestep/blob/5441ffe131b3e046a9397b62285d45a9fdb6e1c3/README.md)
- [comparison_results/PHT_Timestep_RUL_Endpoint_RMSE.csv](https://github.com/ReviveCoding/physical-health-timestep/blob/5441ffe131b3e046a9397b62285d45a9fdb6e1c3/comparison_results/PHT_Timestep_RUL_Endpoint_RMSE.csv)
- [comparison_results/FD002_independent_replication.csv](https://github.com/ReviveCoding/physical-health-timestep/blob/5441ffe131b3e046a9397b62285d45a9fdb6e1c3/comparison_results/FD002_independent_replication.csv)
- [comparison_results/README.md](https://github.com/ReviveCoding/physical-health-timestep/blob/5441ffe131b3e046a9397b62285d45a9fdb6e1c3/comparison_results/README.md)
- [comparison_results/verify_results.py](https://github.com/ReviveCoding/physical-health-timestep/blob/5441ffe131b3e046a9397b62285d45a9fdb6e1c3/comparison_results/verify_results.py)
