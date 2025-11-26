from gen_line import LineRenderer 
from multiprocessing import Pool, cpu_count 
import logging 
import time 

_engine = None

def worker(sample_id):
    global _engine
    if _engine is None:
        _engine = LineRenderer(type="val")  

    return _engine.render_image(sample_id)
   
def main(num_samples=1000, num_process=None): 
    if num_process is None: 
        num_process = cpu_count()
    
    print(f"Generating {num_samples} using {num_process} processes")

    with Pool(processes=num_process) as pool: 
        results = pool.imap_unordered(worker, range(num_samples))
        
        # Process results as they complete
        for i, result in enumerate(results, 1):
            if i % max(1, num_samples // 10) == 0:
                print(f"Progress: {i}/{num_samples} samples completed")
    
    print(f"Dataset generation complete! Created {num_samples} samples.")

if __name__ == '__main__':
    main(num_samples=500)
