from dataclasses import dataclass, fields
import gradio as gr
import threading
import time
import os
import re
import requests
import json
import subprocess
import sys
import ast
import time
from datetime import datetime
import numpy as np
import pandas as pd
import huggingface_hub
from huggingface_hub import snapshot_download
import logging
import psutil
import git
from git import Repo
import redis.asyncio as redis
import plotly.graph_objects as go
import base64
from PIL import Image
import io

print(f'** connecting to redis on port: {os.getenv("REDIS_PORT")} ... ')
pool = redis.ConnectionPool(host="redis", port=int(os.getenv("REDIS_PORT", 6379)), db=0, decode_responses=True, max_connections=10)
r = redis.Redis(connection_pool=pool)
pipe = r.pipeline()

TRELLIS_URL = f'http://container_trellis:{os.getenv("TRELLIS_PORT")}/trellis'
REQUEST_TIMEOUT = 300

def wait_for_trellis():
    start_time = time.time()
    while time.time() - start_time < REQUEST_TIMEOUT:
        try:
            response = requests.post(TRELLIS_URL, json={"req_type": "status"}, timeout=REQUEST_TIMEOUT)
            if response.status_code == 200:
                print("Trellis container is online.")
                return True
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            pass
        time.sleep(5)
    print(f"Timeout: Trellis container did not come online within {REQUEST_TIMEOUT} seconds.")
    return False

LOG_PATH = './logs'
LOGFILE_CONTAINER = './logs/logfile_container_frontend.log'
os.makedirs(os.path.dirname(LOGFILE_CONTAINER), exist_ok=True)
logging.basicConfig(filename=LOGFILE_CONTAINER, level=logging.INFO, format='[%(asctime)s - %(name)s - %(levelname)s - %(message)s]')
logging.info(f' [START] started logging in {LOGFILE_CONTAINER}')

def load_log_file(req_container_name):
    print(f' **************** GOT LOG FILE REQUEST FOR CONTAINER ID: {req_container_name}')
    logging.info(f' **************** GOT LOG FILE REQUEST FOR CONTAINER ID: {req_container_name}')
    try:
        with open(f'{LOG_PATH}/logfile_{req_container_name}.log', "r", encoding="utf-8") as file:
            lines = file.readlines()
            last_20_lines = lines[-20:]
            reversed_lines = last_20_lines[::-1]
            return ''.join(reversed_lines)
    except Exception as e:
        return f'{e}'

DEFAULTS_PATH = "/usr/src/app/utils/defaults.json"
if not os.path.exists(DEFAULTS_PATH):
    logging.info(f' [START] File missing: {DEFAULTS_PATH}')

with open(DEFAULTS_PATH, "r", encoding="utf-8") as f:
    defaults_frontend = json.load(f)["frontend"]
    logging.info(f' [START] SUCCESS! Loaded: {DEFAULTS_PATH}')
    logging.info(f' [START] {len(defaults_frontend["trellis_models"])} supported TRELLIS models found!')

print(f' ~~~~~~~~~~~~~~~~~~~~~~~~ FRONTEND WAITING FOR TRELLIS BOOT')
print(f' ~~~~~~~~~~~~~~~~~~~~~~~~ querying ...')
res_trellis = wait_for_trellis()
print(f' ~~~~~~~~~~~~~~~~~~~~~~~~ true or no?  res_trellis: {res_trellis}')
if res_trellis:
    print(f' ~~~~~~~~~~~~~~~~~~~~~~~~ ok is true... trellis is ready ...')
else:    
    print(f' ~~~~~~~~~~~ ERROR ~~~~~~~~~~~~~ trellis not responding')

async def get_gpu_data():
    try:
        res_gpu_data_all = json.loads(await r.get('db_gpu'))
        return res_gpu_data_all
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return e

async def get_disk_data():
    try:
        res_disk_data_all = json.loads(await r.get('db_disk'))
        return res_disk_data_all
    except Exception as e:
        print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] {e}')
        return e

def load_trellis_model(model_id):
    try:
        response = requests.post(TRELLIS_URL, json={
            "req_type": "load",
            "model": model_id
        }, timeout=60)
        
        if response.status_code == 200:
            return f"Model {model_id} loaded successfully!"
        else:
            return f"Error loading model: {response.json()['result_data']}"
    except Exception as e:
        return f"Error: {str(e)}"

def generate_3d_asset(image_input, model_id, seed, output_formats):
    try:
        # Save uploaded image to temporary file
        if image_input is None:
            return "Please upload an image first", None, None, None
        
        temp_image_path = "/tmp/input_image.png"
        if isinstance(image_input, str):
            # It's already a file path
            temp_image_path = image_input
        else:
            # It's a PIL Image or numpy array from Gradio
            if hasattr(image_input, 'save'):
                image_input.save(temp_image_path)
            else:
                # Convert numpy array to PIL Image and save
                Image.fromarray(image_input).save(temp_image_path)
        
        # Prepare generation request
        generation_data = {
            "req_type": "generate",
            "image_path": temp_image_path,
            "seed": seed,
            "output_formats": output_formats
        }
        
        print(f"Sending generation request for image: {temp_image_path}")
        response = requests.post(TRELLIS_URL, json=generation_data, timeout=300)
        
        if response.status_code == 200:
            result = response.json()["result_data"]
            
            # For demo purposes, create placeholder outputs
            # In a real implementation, you would get actual 3D asset paths from TRELLIS
            gaussian_video = None
            radiance_video = None
            mesh_video = None
            
            # Create placeholder visualization
            fig = go.Figure(data=[go.Mesh3d(
                x=[0, 1, 2, 0],
                y=[0, 0, 1, 2],
                z=[0, 2, 0, 1],
                colorbar_title='z',
                colorscale=[[0, 'gold'],
                          [0.5, 'mediumturquoise'],
                          [1, 'magenta']],
                intensity=[0, 0.33, 0.66, 1],
                i=[0, 0, 0, 1],
                j=[1, 2, 3, 2],
                k=[2, 3, 1, 3],
                name='3D Mesh',
                showscale=True
            )])
            
            fig.update_layout(
                title="Generated 3D Asset Preview",
                scene=dict(
                    xaxis_title='X',
                    yaxis_title='Y',
                    zaxis_title='Z',
                )
            )
            
            return f"Generation completed! {result}", fig, "Placeholder: Gaussian Video", "Placeholder: Mesh Video"
        else:
            return f"Error in generation: {response.json()['result_data']}", None, None, None
            
    except Exception as e:
        return f"Error: {str(e)}", None, None, None

def clear_gpu_memory():
    try:
        response = requests.post(TRELLIS_URL, json={"req_type": "clear"}, timeout=30)
        if response.status_code == 200:
            return "GPU memory cleared successfully!"
        else:
            return f"Error clearing memory: {response.json()['result_data']}"
    except Exception as e:
        return f"Error: {str(e)}"

def create_app():
    with gr.Blocks(theme=gr.themes.Soft(), title="TRELLIS 3D Generation") as app:
        gr.Markdown("# 🎯 TRELLIS 3D Generation")
        gr.Markdown("Generate 3D assets from images using Microsoft TRELLIS")
        
        with gr.Tabs() as main_tabs:
            with gr.TabItem("3D Generation", id="generation"):
                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Group():
                            image_input = gr.Image(
                                label="Input Image",
                                type="filepath",
                                height=300
                            )
                            
                            model_selector = gr.Dropdown(
                                choices=defaults_frontend["trellis_models"],
                                value="JeffreyXiang/TRELLIS-image-large",
                                label="TRELLIS Model",
                                info="Select which TRELLIS model to use"
                            )
                            
                            seed_input = gr.Number(
                                value=42,
                                label="Random Seed",
                                precision=0
                            )
                            
                            output_formats = gr.CheckboxGroup(
                                choices=["gaussian", "radiance_field", "mesh"],
                                value=["gaussian", "radiance_field", "mesh"],
                                label="Output Formats"
                            )
                        
                        with gr.Row():
                            load_model_btn = gr.Button("Load Model", variant="secondary")
                            generate_btn = gr.Button("Generate 3D", variant="primary")
                            clear_memory_btn = gr.Button("Clear GPU Memory", variant="stop")
                    
                    with gr.Column(scale=2):
                        status_output = gr.Textbox(
                            label="Status",
                            lines=3,
                            max_lines=6
                        )
                        
                        with gr.Tabs():
                            with gr.TabItem("3D Preview"):
                                plot_output = gr.Plot(
                                    label="3D Visualization"
                                )
                            
                            with gr.TabItem("Gaussian Splatting"):
                                gaussian_video = gr.Video(
                                    label="3D Gaussian Output",
                                    height=400
                                )
                            
                            with gr.TabItem("Mesh Output"):
                                mesh_video = gr.Video(
                                    label="Mesh Output",
                                    height=400
                                )
            
            with gr.TabItem("System Info", id="system"):
                with gr.Row():
                    with gr.Column():
                        gpu_info = gr.JSON(
                            label="GPU Information",
                            every=5
                        )
                    
                    with gr.Column():
                        disk_info = gr.JSON(
                            label="Disk Information",
                            every=10
                        )
                
                with gr.Row():
                    log_display = gr.Textbox(
                        label="Recent Logs",
                        lines=10,
                        max_lines=20
                    )
                    
                    refresh_logs_btn = gr.Button("Refresh Logs")
        
        # Event handlers
        load_model_btn.click(
            load_trellis_model,
            inputs=[model_selector],
            outputs=[status_output]
        )
        
        generate_btn.click(
            generate_3d_asset,
            inputs=[image_input, model_selector, seed_input, output_formats],
            outputs=[status_output, plot_output, gaussian_video, mesh_video]
        )
        
        clear_memory_btn.click(
            clear_gpu_memory,
            outputs=[status_output]
        )
        
        refresh_logs_btn.click(
            lambda: load_log_file("container_frontend"),
            outputs=[log_display]
        )
        
        # Periodic updates
        gpu_info.load(
            get_gpu_data,
            every=5
        )
        
        disk_info.load(
            get_disk_data,
            every=10
        )
    
    return app

if __name__ == "__main__":
    print(f'[{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}] @@@@ START GRADIO ...')
    app = create_app()
    app.launch(server_name=f'{os.getenv("FRONTEND_IP")}', server_port=int(os.getenv("FRONTEND_PORT")))