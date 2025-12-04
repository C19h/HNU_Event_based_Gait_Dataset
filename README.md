# Summary

This is the dataset and  preprocessing code for DAVIS346-Gait-RGE

If you use any of this dataset, please cite the following publication:

> ```
> @article{chen2025fusing,
>     title={Fusing Events and Frames for Robust Gait Recognition},
>     author={Chen, Liaogehao and Zhang, Zhenjun and Li, Changchang and Wang, Yaonan},
>     journal={IEEE Transactions on  Circuits and Systems for Video Technology},
>     year={2025},
>     publisher={IEEE}
> }
> ```

# Data

- **DAVIS346-Gait-RGE**: https://pan.quark.cn/s/64b28ca5c89b?pwd=dqKz , extraction code: dqKz

# Preprocess

- Download the [pre-trained model](https://drive.google.com/drive/folders/1blvrnbZP3IPNOOYhQzdz5Ml4z-vnKBb9?usp=drive_link) (best.pt and E2VID.pt), and place it in the `./pretrained` folder
- Install dependenices:
  - pytorch >= 1.10
  - torchvision
  - ultralytics
  - opencv-python
  - tqdm
  - glob
  - pickle
  - uuid
  - joblib
  - ultralytics
  - PIL
- Download the **DAVIS346-Gait-RGE** dataset and place the dataset into the `./db` directory. Run `python ./preprocessor.py`
