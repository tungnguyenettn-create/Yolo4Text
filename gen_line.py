import os
import random
import xml.etree.ElementTree as ET

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from PIL import Image
import string 

class LineRenderer:
    def __init__(self,input_folder='Datasets/InkData_line', output_folder = 'Datasets', type = 'train'):
        self.line_height_range = (25, 50)  # pixels
        
        self.line_spacing_range_dense = (-5, -2)  # pixels between lines
        self.line_spacing_range_sparse = (50, 100) 
        
        self.margin_range = (5,50)
        self.margin_range_dense = (5, 50)  # pixels left/right margin
        self.margin_range_sparse = (400, 600)

        self.image_width = 800  # pixels
        self.image_height = 600  # pixels
        
        self.line_weight_range = (0.5, 1.5)
        self.input_folder =  input_folder

        self.background_color_range = (210, 255)
        self.line_color_range = (0, 130)

        self.dataset = self.load_dataset()
        self.loader = self.yield_line()
        
        os.makedirs(output_folder, exist_ok=True) 
        os.makedirs(os.path.join(output_folder, 'images', type), exist_ok=True) 
        os.makedirs(os.path.join(output_folder, 'labels', type), exist_ok=True) 
        
        
        self.images_dir = os.path.join(output_folder, 'images', type)
        self.labels_dir = os.path.join(output_folder, 'labels', type)


    def load_dataset(self):
        """Collect all .inkml files from InkData_line folder."""
        dataset = []
        for root, dirs, files in os.walk(self.input_folder):
            for f in files:
                if f.endswith(".inkml"):
                    dataset.append(os.path.join(root, f))
        dataset = np.random.permutation(dataset)
        return dataset

    def yield_line(self):
        """Yield one normalized line from each traceGroup inside inkml."""
        for f in self.dataset:
            tree = ET.parse(f)
            root = tree.getroot()

            for trace_group in root.findall("traceGroup"):
                traces = []
                min_x = float("inf")
                min_y = float("inf")
                max_x = -float("inf")
                max_y = -float("inf")

                # --- parse each trace ---
                for trace in trace_group.findall("trace"):
                    raw = trace.text
                    pts = [tok.split(" ") for tok in raw.split(",")]
                    pts = np.array([[int(num) for num in p if num != ""] for p in pts]).T

                    traces.append(pts)

                    min_x = min(min_x, np.min(pts[0]))
                    max_x = max(max_x, np.max(pts[0]))
                    min_y = min(min_y, np.min(pts[1]))
                    max_y = max(max_y, np.max(pts[1]))

                # --- normalize all traces in this group ---
                # Use the larger dimension to preserve aspect ratio
                scale = max(max_x - min_x, max_y - min_y)
                
                normalized = []
                for t in traces:
                    norm = np.empty_like(t, dtype=float)
                    norm[0] = (t[0] - min_x) / scale
                    norm[1] = (t[1] - min_y) / scale
                    normalized.append(norm)

                yield normalized

    def render(self, output_path=None, return_labels=False):
        if random.random() > 0.7: 
            line_num = random.randint(20, 25) 
        else: 
            line_num = random.randint(5, 10 )

        # Create figure in pixel dimensions
        fig = plt.figure(figsize=(self.image_width / 100, self.image_height / 100), dpi=100)
        ax = plt.axes([0, 0, 1, 1])

        bg_color = np.random.uniform(*self.background_color_range, size=3) / 255.0
        ax.set_facecolor(bg_color)
        fig.patch.set_facecolor(bg_color)

        # Set limits in pixels for easier reasoning
        ax.set_xlim(0, self.image_width)
        ax.set_ylim(0, self.image_height)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.invert_yaxis()

        # Start with top margin (in pixels)
        top_margin = np.random.uniform(*self.margin_range)
        y_position = top_margin
        
        labels = []
        bboxes = []

        for i in range(line_num):
            # Random parameters for this line (all in pixels)
            line_height = np.random.uniform(*self.line_height_range)
            line_weight = np.random.uniform(*self.line_weight_range)
            line_color = np.random.uniform(*self.line_color_range, size=3) / 255.0
            
            if random.random() < 0.7:
                margin_x = np.random.uniform(*self.margin_range_dense) 
            else: 
                margin_x = np.random.uniform(*self.margin_range_sparse)
            
            if random.random() < 0.7: 

                line_spacing = np.random.uniform(*self.line_spacing_range_dense) 
            
            else: 
                line_spacing = np.random.uniform(*self.line_spacing_range_sparse)
            
            # Get traces
            try:
                traces = next(self.loader)
            except StopIteration:
                # Reset loader if we run out of data
                self.loader = self.yield_line()
                traces = next(self.loader)

            # Calculate the extent of the normalized traces
            all_x = np.concatenate([trace[0] for trace in traces])
            all_y = np.concatenate([trace[1] for trace in traces])
            
            trace_height_norm = np.max(all_y) - np.min(all_y)
            
            # Scale factor: we want the trace height to be line_height pixels
            # Since trace is normalized (around 0-1), we scale by line_height
            scale_factor = line_height / trace_height_norm if trace_height_norm > 0 else line_height
            
            # Calculate actual bounding box
            scaled_traces = []
            min_x_scaled = float('inf')
            max_x_scaled = -float('inf')
            min_y_scaled = float('inf')
            max_y_scaled = -float('inf')
            
            for trace in traces:
                scaled = np.copy(trace)
                scaled[0] = trace[0] * scale_factor + margin_x
                scaled[1] = trace[1] * scale_factor + y_position
                scaled_traces.append(scaled)
                
                min_x_scaled = min(min_x_scaled, np.min(scaled[0]))
                max_x_scaled = max(max_x_scaled, np.max(scaled[0]))
                min_y_scaled = min(min_y_scaled, np.min(scaled[1]))
                max_y_scaled = max(max_y_scaled, np.max(scaled[1]))
            
            # Bounding box in pixel coordinates
            bboxes.append((min_x_scaled, min_y_scaled, max_x_scaled, max_y_scaled))
            labels.append(f"line_{i}")

            # Render the scaled traces
            for scaled in scaled_traces:
                ax.plot(
                    scaled[0],
                    scaled[1],
                    color=line_color,
                    linewidth=line_weight,
                    antialiased=True,
                )

            # Move y_position down for next line
            actual_height = max_y_scaled - min_y_scaled
            y_position += actual_height + line_spacing

            # Check if we've exceeded the image height (with bottom margin)
            bottom_margin = np.random.uniform(*self.margin_range)
            if y_position + line_height + bottom_margin >= self.image_height:
                break

        # Convert to PIL image
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        buf = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8)
        w, h = fig.canvas.get_width_height()
        img = buf.reshape(h, w, 4)
        img = Image.fromarray(img[:, :, :3])

        plt.close(fig)

        if output_path:
            img.save(output_path)

        if return_labels:
            label_info = {
                'labels': labels,
                'bboxes': bboxes,
                'image_size': (self.image_width, self.image_height)
            }
            return img, label_info

        return img
    
    def render_image(self, file_nums = 100):
        file_name = ''.join(random.choices(string.ascii_letters + string.digits, k = 20))
        image_name = os.path.join(self.images_dir,file_name +'.png') 
        label_name = os.path.join(self.labels_dir, file_name + '.txt') 
        img, labels = self.render(return_labels=True) 
        bboxes = labels["bboxes"]   # list of [xmin, ymin, xmax, ymax]

        bboxes_np = np.array(bboxes)  # shape (N, 4)

        new_bboxes = np.zeros_like(bboxes_np)

        # convert each bounding box
        for i, (xmin, ymin, xmax, ymax) in enumerate(bboxes_np):
            xmin = max(0, xmin) 
            ymin = max(0, ymin) 
            xmax = min(self.image_width, xmax) 
            ymax = min(self.image_height, ymax)

            new_bboxes[i, 0] = (xmin + xmax) / 2 / self.image_width
            new_bboxes[i, 1] = (ymin + ymax) / 2 / self.image_height
            new_bboxes[i, 2] = (xmax - xmin) / self.image_width
            new_bboxes[i, 3] = (ymax - ymin) / self.image_height

            
        label_string = [
            f"0 {box[0]} {box[1]} {box[2]} {box[3]}\n"
            for box in new_bboxes
        ]

        with open(label_name, "w") as f:
            f.writelines(label_string)
        img.save(image_name) 