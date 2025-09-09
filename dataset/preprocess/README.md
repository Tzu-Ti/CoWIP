# Data Preprocessing
## Registration with CSI and RGB

### Data directory format
```shell=!
CSI_dataset_multi_envs
|-- parsed
|
`-- raw
    |-- csi0
        |-- empty
            |-- M1
                |-- A
                    |-- timestamp
                        |-- timestamp.csi
        |-- env0
        |-- env1
        .
        .
        .
        |-- envxx
    |-- csi1|  
    .
    .
    .  
    |-- rgb|
        |-- empty
            |-- M1
                |-- A
                    |-- timestamp
                        |-- timestamp.jpg
        |-- env0
        |-- env1
        .
        .
        .
        |-- envxx
```
### Check CSI collecting enough data
```shell=
# for multi envs dataset, example:
$ python3 check_csi.py --dataset_root ~/bindingvolume/CSI_dataset_multi_envs/raw --glob_path empty/M1/[ABCDE]
# for UNCC dataset, example:
$ python3 check_csi.py --dataset_root ~/bindingvolume/CSI_UNCC/raw/ --glob_path env0/F1/*
```
### Parsing CSI
```shell=
$ python3 parsing_csi.py --dataset_root ~/bindingvolume/CSI_dataset_multi_envs/raw --glob_path empty/M1/[ABCDE] --csi_subcarrier 2025 --csi_length 25 --num_workers 8 # for multi_envs
$ python3 parsing_csi.py --dataset_root ~/bindingvolume/CSI_UNCC/raw --glob_path */[FM][12]/* --csi_subcarrier 2025 --csi_length 25 --num_workers 8 # for UNCC
```