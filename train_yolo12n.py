from ultralytics.models import YOLO
import random, numpy as np, torch, argparse

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)

    model = YOLO("ultralytics/cfg/models/12/yolo12n_DSAM_me.yaml")

    results = model.train(
        data='ultralytics/cfg/data/data.yaml',
        epochs=800,
        imgsz=1024,
        batch=16,
        optimizer='SGD',
        project='runs/train-pose',
        name=f"corn_DSAM_seed_{args.seed}",  
        amp=False,
        seed=args.seed
    )
