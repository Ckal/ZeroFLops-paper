# A/B results

Updated 2026-11-26 22:29. Best validation bits per byte, lower is better. Each run: the same short training.

- base: 1.1722, 1.1734 (mean 1.1728, chance wobble 0.0012)
- counts as better: a mean of two seeds below 1.1704

| experiment | tables | what differs | seeds | best val | mean | vs base | verdict |
|---|---|---|---|---|---|---|---|
| base | wide |  | 2 | 1.1722 / 1.1734 | 1.1728 | +0.0000 |  |
| cache48 | wide | --cache_orders 2,3,4,5,6,8,10,12,16,24,32,48 | 1 | 1.1722 | 1.1722 | -0.0006 | no difference |
| keep16 | wide | --cache_keep 16 | 1 | 1.1733 | 1.1733 | +0.0005 | no difference |
| hist16k | wide | --doc_hist 16384 | 1 | 1.1730 | 1.1730 | +0.0002 | no difference |
| ccache | wide | --class_cache 1 | 2 | 1.1685 / 1.1689 | 1.1687 | -0.0041 | **better** |
| long32 | wlong |  | 1 | 1.1723 | 1.1723 | -0.0005 | no difference |
| order6 | word6 |  | 2 | 1.1706 / 1.1696 | 1.1701 | -0.0027 | **better** |
| senses2 | wide | --senses 1 | 2 | 1.1683 / 1.1676 | 1.1679 | -0.0049 | **better** |
| gatepos | wide | --gate_pos 1 | 2 | 1.1527 / 1.1527 | 1.1527 | -0.0201 | **better** |
| senses_pos | wide | --senses 1 --gate_pos 1 | 2 | 1.1483 / 1.1475 | 1.1479 | -0.0249 | **better** |
| layers12 | wide | --layers 12 | 2 | 1.1575 / 1.1556 | 1.1565 | -0.0163 | **better** |
| loop2 | wide | --loop 2:6:2 | 2 | 1.1566 / 1.1574 | 1.1570 | -0.0158 | **better** |
| steps30k | wide | --steps 30000 | 2 | 1.1464 / 1.1445 | 1.1455 | -0.0273 | **better** |
