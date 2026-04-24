from pathlib import Path
import time
import logging
import math
import torch.nn.functional as F
import torch

def create_logger(root_dir, des=''):
    root_output_dir = Path(root_dir)
    # set up logger
    if not root_output_dir.exists():
        print('=> creating {}'.format(root_output_dir))
        root_output_dir.mkdir(exist_ok=True, parents=True)
    time_str = time.strftime('%Y-%m-%d-%H-%M')
    log_file = '{}_{}.log'.format(time_str, des)
    final_log_file = root_output_dir / log_file
    head = '%(asctime)-15s %(message)s'
    logging.basicConfig(filename=str(final_log_file), format=head)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    console = logging.StreamHandler()
    logging.getLogger('').addHandler(console)
    return logger

def exists(x):
    return x is not None
def cycle(dl):
    while True:
        for data in dl:
            yield data
def has_int_squareroot(num):
    return (math.sqrt(num) ** 2) == num

def normalize_ae_input(img):
    img = (img * 2.0) - 1.0
    return img

def denormalize_ae_output(img):
    img = (img + 1.0) / 2.0
    img = img.clamp(0, 1)
    return img

def dict2str(dict):
    s = ''
    for k, v in dict.items():
        s += "{}: {:.5f}, ".format(k, v)
    return s

def calc_loss(pred, target, metrics):
    batch_size = target.size(0)
    batch_mse = F.mse_loss(pred, target, reduction='mean')
    metrics['total_mse_sum'] += batch_mse.item() * batch_size

    batch_target_power = torch.mean(target ** 2)
    metrics['total_target_power_sum'] += batch_target_power.item() * batch_size

def print_metric(metrics, total_samples):
    # print_metrics_test(metrics, epoch_samples, 'mse')
    # Final RMSE: Sqrt of the average of all individual squared errors
    final_rmse = (metrics['total_mse_sum'] / total_samples) ** 0.5
    # Final NMSE: Total MSE divided by total target power
    final_nmse = metrics['total_mse_sum'] / (metrics['total_target_power_sum'] + 1e-8)
    final_mse = metrics['total_mse_sum'] / total_samples
    print(f"Final RMSE: {final_rmse:.4f}")
    print(f"Final NMSE: {final_nmse:.4f}")
    print(f"Final MSE: {final_mse:.5f}")
    print(f"Total data sample num: {total_samples}")
    return final_rmse, final_nmse, final_mse