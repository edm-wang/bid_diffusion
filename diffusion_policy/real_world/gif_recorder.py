"""
Simple GIF recorder that collects frames and saves them as animated GIF.
"""

import numpy as np
from PIL import Image
import os
from pathlib import Path


class GIFRecorder:
    def __init__(self, fps=10, scale=320):
        """
        Initialize GIF recorder.
        
        Args:
            fps: Frames per second for the GIF
            scale: Width to scale the GIF to (height auto-calculated)
        """
        self.fps = fps
        self.scale = scale
        self.frames = []
        self.file_path = None
        self.is_recording = False
        
    def start(self, file_path):
        """Start recording to the specified file path."""
        self.file_path = file_path
        self.frames = []
        self.is_recording = True
        
        # Create output directory if it doesn't exist
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        
    def write_frame(self, frame):
        """Write a frame to the recorder."""
        if not self.is_recording:
            return
            
        # Convert frame to PIL Image and resize
        if isinstance(frame, np.ndarray):
            if frame.dtype != np.uint8:
                frame = (frame * 255).astype(np.uint8)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(frame)
            
            # Resize if needed
            if self.scale is not None:
                # Calculate new height maintaining aspect ratio
                w, h = pil_image.size
                new_h = int(h * self.scale / w)
                pil_image = pil_image.resize((self.scale, new_h), Image.Resampling.LANCZOS)
            
            self.frames.append(pil_image)
    
    def stop(self):
        """Stop recording and save the GIF."""
        if not self.is_recording or not self.frames:
            return
            
        try:
            # Save as animated GIF
            if self.frames:
                duration = int(1000 / self.fps)  # Duration in milliseconds
                self.frames[0].save(
                    self.file_path,
                    save_all=True,
                    append_images=self.frames[1:],
                    duration=duration,
                    loop=0  # Infinite loop
                )
                print(f"✅ GIF saved: {self.file_path}")
        except Exception as e:
            print(f"❌ Failed to save GIF: {e}")
        finally:
            self.is_recording = False
            self.frames = []
    
    def is_ready(self):
        """Check if recorder is ready to record."""
        return self.is_recording



