import gradio as gr
from ultralytics import YOLO
import cv2
import pandas as pd

# Load trained model
model = YOLO("best.pt")


def detect_face_masks(image, confidence):

    if image is None:
        return None, pd.DataFrame()

    # Run inference
    results = model.predict(
        source=image,
        conf=confidence,
        verbose=False
    )

    result = results[0]

    # Annotated image
    annotated_image = result.plot()

    annotated_image = cv2.cvtColor(
        annotated_image,
        cv2.COLOR_BGR2RGB
    )

    # Detection details
    detections = []

    if result.boxes is not None:

        for box in result.boxes:

            class_id = int(box.cls[0])

            conf = float(box.conf[0])

            label = model.names[class_id]

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections.append(
                {
                    "Class": label,
                    "Confidence": round(conf, 3),
                    "x1": int(x1),
                    "y1": int(y1),
                    "x2": int(x2),
                    "y2": int(y2)
                }
            )

    detections_df = pd.DataFrame(detections)

    return annotated_image, detections_df


with gr.Blocks(
    title="Face Mask Detection System"
) as demo:

    gr.Markdown(
        """
        # 😷 Face Mask Detection System
        
        Detect:
        
        - With Mask
        - Without Mask
        - Mask Worn Incorrectly
        
        ### Features
        - Upload Image
        - Webcam Detection
        - Confidence Threshold Control
        - Bounding Box Visualization
        - Detection Summary
        
        Powered by YOLO
        """
    )

    with gr.Row():

        input_image = gr.Image(
            sources=["upload", "webcam"],
            type="numpy",
            label="Input Image"
        )

        output_image = gr.Image(
            label="Detection Result"
        )

    confidence_slider = gr.Slider(
        minimum=0.10,
        maximum=1.00,
        value=0.30,
        step=0.05,
        label="Confidence Threshold"
    )

    detect_btn = gr.Button(
        "🔍 Detect Face Masks",
        variant="primary"
    )

    detections_table = gr.Dataframe(
        headers=[
            "Class",
            "Confidence",
            "x1",
            "y1",
            "x2",
            "y2"
        ],
        label="Detection Details"
    )

    detect_btn.click(
        fn=detect_face_masks,
        inputs=[
            input_image,
            confidence_slider
        ],
        outputs=[
            output_image,
            detections_table
        ]
    )

    gr.Markdown(
        """
        ### Class Labels
        
        - **with_mask**
        - **without_mask**
        - **mask_weared_incorrect**
        
        Upload an image or capture one using your webcam and click **Detect Face Masks**.
        """
    )

demo.launch()