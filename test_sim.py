import time
import numpy as np
from PIL import Image
from sim import Pool, suite

if __name__ == "__main__":
    s = suite()
    print([s.get_task(i).language for i in range(10)])
    t = time.time(); p = Pool(2); obs = p.reset([(0, 0), (1, 0)])
    print("reset", round(time.time() - t, 1), obs[0]["agent"].shape, obs[0]["state"])
    t = time.time()
    for k in range(50):
        out = p.step([0, 1], [[0, 0, 0, 0, 0, 0, -1]] * 2)
    print("50 steps", round(time.time() - t, 2))
    Image.fromarray(np.concatenate([obs[0]["agent"], obs[0]["wrist"]], 1)).save("/tmp/sim0.png")
    p.close()
