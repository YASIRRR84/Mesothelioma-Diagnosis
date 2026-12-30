# Tile manifest

The training CSV requires group,split,tile,label,time,event. Use train or test for split, a relative tile path, and a binary patient label. Group all tiles from one patient under a single group identifier. Specify positive follow-up time and binary event status together or leave both blank. Provide both classes in both partitions. The separate held-out evaluator uses the schema in predictions_header.csv.
