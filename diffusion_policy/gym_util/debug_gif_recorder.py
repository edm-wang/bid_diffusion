"""
Enhanced GIF recorder with text overlay capabilities for debugging.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
from pathlib import Path


class DebugGIFRecorder:
    def __init__(self, fps=10, scale=320):
        """
        Initialize debug GIF recorder with text overlay capabilities.
        
        Args:
            fps: Frames per second for the GIF
            scale: Width to scale the GIF to (height auto-calculated)
        """
        self.fps = fps
        self.scale = scale
        self.frames = []
        self.file_path = None
        self.is_recording = False
        
        # Debug information
        self.debug_info = {
            'phase': 'Initializing',
            'grasp_position': 'Unknown',
            'attempt': '0/5',
            'status': 'Starting',
            'strategy': 'Unknown'
        }
        
    def set_debug_info(self, **kwargs):
        """Set debug information to display on frames."""
        self.debug_info.update(kwargs)
    
    def start(self, file_path):
        """Start recording to the specified file path."""
        self.file_path = file_path
        self.frames = []
        self.is_recording = True
        
        # Create output directory if it doesn't exist
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        
    def write_frame(self, frame):
        """Write a frame to the recorder with debug overlay."""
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
            
            # Add debug overlay
            pil_image = self._add_debug_overlay(pil_image)
            
            self.frames.append(pil_image)
    
    def _add_debug_overlay(self, image):
        """Add debug text overlay to the image."""
        # Create a copy to avoid modifying the original
        overlay_image = image.copy()
        draw = ImageDraw.Draw(overlay_image)
        
        # Try to load a font, fallback to default if not available
        try:
            # Try to use a larger font for better visibility
            font_size = max(12, min(overlay_image.width, overlay_image.height) // 40)
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size)
        except (OSError, IOError):
            try:
                font = ImageFont.load_default()
            except:
                font = None
        
        # Define text positions and colors
        text_y_start = 10
        line_height = 20
        text_color = (255, 255, 255)  # White text
        outline_color = (0, 0, 0)      # Black outline for contrast
        
        # Debug information to display (essential information)
        debug_lines = [
            f"Mode: {self.debug_info.get('mode', 'Unknown')}",
            f"Grasp: {self.debug_info.get('grasp_position', 'Unknown')}",
            f"Segment: {self.debug_info.get('segment', 'Unknown')}",
            f"Attempt: {self.debug_info.get('attempt', '0/5')}"
        ]
        
        # Draw each line of debug information
        for i, line in enumerate(debug_lines):
            y_pos = text_y_start + i * line_height
            
            # Draw text outline for better visibility
            if font:
                # Draw outline (black background)
                for dx in [-1, 0, 1]:
                    for dy in [-1, 0, 1]:
                        if dx != 0 or dy != 0:
                            draw.text((10 + dx, y_pos + dy), line, font=font, fill=outline_color)
                
                # Draw main text
                draw.text((10, y_pos), line, font=font, fill=text_color)
            else:
                # Fallback without font
                draw.text((10, y_pos), line, fill=text_color)
        
        # Bottom-of-screen overlays for positions (nut, cube, grasp)
        try:
            nut_pos = self.debug_info.get('nut_position')
            cube_pos = self.debug_info.get('cube_position')
            grasp_pos = self.debug_info.get('grasp_position_xyz')
            
            
            bottom_lines = []
            if nut_pos is not None:
                bottom_lines.append(f"Nut: {np.array(nut_pos).round(3).tolist()}")
            if cube_pos is not None:
                bottom_lines.append(f"Cube: {np.array(cube_pos).round(3).tolist()}")
            if grasp_pos is not None:
                bottom_lines.append(f"Grasp: {np.array(grasp_pos).round(3).tolist()}")
            
            # Always show something at bottom for debugging
            if not bottom_lines:
                bottom_lines = ["Nut: None", "Cube: None", "Grasp: None"]
            
            # compute starting y from bottom
            h = overlay_image.height
            lines_h = len(bottom_lines) * line_height
            y_start = max(10, h - lines_h - 10)
            for i, line in enumerate(bottom_lines):
                y = y_start + i * line_height
                if font:
                    for dx in [-1, 0, 1]:
                        for dy in [-1, 0, 1]:
                            if dx != 0 or dy != 0:
                                draw.text((10 + dx, y + dy), line, font=font, fill=outline_color)
                    draw.text((10, y), line, font=font, fill=text_color)
                else:
                    draw.text((10, y), line, fill=text_color)
        except Exception as e:
            # Debug fallback - show error
            try:
                h = overlay_image.height
                error_text = f"Overlay Error: {str(e)[:50]}"
                if font:
                    for dx in [-1, 0, 1]:
                        for dy in [-1, 0, 1]:
                            if dx != 0 or dy != 0:
                                draw.text((10 + dx, h - 30 + dy), error_text, font=font, fill=outline_color)
                    draw.text((10, h - 30), error_text, font=font, fill=text_color)
                else:
                    draw.text((10, h - 30), error_text, fill=text_color)
            except:
                pass
        
        return overlay_image
    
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
                print(f"✅ Debug GIF saved: {self.file_path}")
        except Exception as e:
            print(f"❌ Failed to save debug GIF: {e}")
        finally:
            self.is_recording = False
            self.frames = []
    
    def is_ready(self):
        """Check if recorder is ready to record."""
        return self.is_recording
