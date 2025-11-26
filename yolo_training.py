from ultralytics import YOLO 
import albumentations as A 
transform = A.Compose([
A.ColorJitter(
    brightness=[0.95, 1.05],
    contrast=[0.95, 1.05],
),  
A.RandomBrightnessContrast(
    brightness_limit=[-0.1, 0.1],
    contrast_limit=[-0.1, 0.1],
    brightness_by_max=True,
    ensure_safe_range=True,
    p=1
),
A.GaussNoise(
    std_range=[0.01, 0.05],
    mean_range=[0, 0],
    per_channel=True,
    noise_scale_factor=1,
    p=1
),
A.SaltAndPepper(
    amount=[0.01, 0.05],
    salt_vs_pepper=[0.4, 0.6],
    p=1
)
])
model = YOLO('detect/train/weights/best.pt') 
results = model.train(
    data = 'data.yaml', 
    epochs = 200, 
    batch = 16, 
    exist_ok = True, 
    optimizer = 'Adam', 
    dfl = 5.0, 
    augmentations = transform,
    resume = True, 
    plots = True
)