#!/usr/bin/env python3

"""
OCR Subnet Client

A Python client for connecting to the OCR Bittensor subnet to perform
Optical Character Recognition (OCR) on images and PDF documents.

Features:
- Process images and PDFs through the OCR subnet
- Generate output images with bounding boxes around detected text
- Export results as JSON or plain text
- Support for multiple miner selection strategies

Usage:
    # Basic OCR processing
    client = OCRClient()
    result = await client.process_image("path/to/image.jpg")
    print(result)

    # Process and generate visualization
    result = await client.process_and_visualize(
        image_input="path/to/image.jpg",
        output_image_path="output_with_boxes.jpg"
    )

    # Command line usage
    python main.py --image_path image.jpg --output-image output_with_boxes.jpg
"""

import os
import io
import base64
import asyncio
import argparse
from typing import List, Dict, Optional, Union
from pathlib import Path

import bittensor as bt
from PIL import Image, ImageDraw, ImageFont
import fitz  # PyMuPDF

# Import OCR subnet protocol
try:
    from ocr_subnet.protocol import OCRSynapse
    from ocr_subnet.utils.image import serialize, deserialize, draw_boxes
except ImportError:
    print(
        "Warning: OCR subnet package not found. Make sure to install the subnet package."
    )
    print("You can install it by running: pip install -e . in the subnet directory")


class OCRClient:
    """
    A client for connecting to the OCR Bittensor subnet.

    This client handles:
    - Setting up Bittensor connections
    - Converting images to the required format
    - Sending OCR requests to miners
    - Processing and returning results
    """

    def __init__(
        self,
        wallet_name: str = "default",
        wallet_hotkey: str = "default",
        network: str = "test",
        netuid: int = 1,
        subtensor_endpoint: Optional[str] = None,
    ):
        """
        Initialize the OCR client.

        Args:
            wallet_name: Name of the wallet to use
            wallet_hotkey: Hotkey name for the wallet
            network: Network to connect to ("test", "main", "local")
            netuid: Network UID of the OCR subnet
            subtensor_endpoint: Custom subtensor endpoint (optional)
        """
        self.wallet_name = wallet_name
        self.wallet_hotkey = wallet_hotkey
        self.network = network
        self.netuid = netuid
        self.subtensor_endpoint = subtensor_endpoint

        # Initialize Bittensor components
        self._setup_bittensor()

    def _setup_bittensor(self):
        """Set up Bittensor wallet, subtensor, and metagraph."""
        try:
            # Create wallet
            self.wallet = bt.wallet(name=self.wallet_name, hotkey=self.wallet_hotkey)

            # Create subtensor connection
            if self.subtensor_endpoint:
                self.subtensor = bt.subtensor(
                    network=self.network, endpoint=self.subtensor_endpoint
                )
            else:
                self.subtensor = bt.subtensor(network=self.network)

            # Get metagraph for the OCR subnet
            self.metagraph = self.subtensor.metagraph(self.netuid)

            # Create dendrite for sending requests
            self.dendrite = bt.dendrite(wallet=self.wallet)

            print(f"✅ Connected to subnet {self.netuid} on {self.network}")
            print(f"📊 Found {len(self.metagraph.axons)} miners in the subnet")

        except Exception as e:
            print(f"❌ Failed to setup Bittensor components: {e}")
            raise

    def _convert_to_base64(self, image_path: Union[str, Path, Image.Image]) -> str:
        """
        Convert an image file or PIL Image to base64 string.

        Args:
            image_path: Path to image file, or PIL Image object

        Returns:
            Base64 encoded string of the image
        """
        if isinstance(image_path, (str, Path)):
            image_path = Path(image_path)

            if not image_path.exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")

            # Handle PDF files
            if image_path.suffix.lower() == ".pdf":
                return self._pdf_to_base64(image_path)

            # Handle regular image files
            with Image.open(image_path) as img:
                # Convert to RGB if necessary
                if img.mode != "RGB":
                    img = img.convert("RGB")
                return serialize(img)

        elif isinstance(image_path, Image.Image):
            # Handle PIL Image objects
            if image_path.mode != "RGB":
                image_path = image_path.convert("RGB")
            return serialize(image_path)

        else:
            raise ValueError("Input must be a file path or PIL Image object")

    def _pdf_to_base64(self, pdf_path: Path) -> str:
        """
        Convert the first page of a PDF to base64 image.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Base64 encoded string of the first page
        """
        try:
            doc = fitz.open(pdf_path)
            page = doc[0]  # Get first page

            # Render page as image
            mat = fitz.Matrix(2.0, 2.0)  # Higher resolution
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("ppm")

            # Convert to PIL Image and then to base64
            img = Image.open(io.BytesIO(img_data))
            doc.close()

            return serialize(img)

        except Exception as e:
            raise ValueError(f"Failed to convert PDF to image: {e}")

    def get_available_miners(self) -> List[Dict]:
        """
        Get list of available miners in the subnet.

        Returns:
            List of miner information dictionaries
        """
        miners = []
        for i, axon in enumerate(self.metagraph.axons):
            if axon.is_serving:
                miners.append(
                    {
                        "uid": i,
                        "hotkey": self.metagraph.hotkeys[i],
                        "ip": axon.ip,
                        "port": axon.port,
                        "stake": float(self.metagraph.S[i]),
                        "trust": float(self.metagraph.T[i]),
                        "consensus": float(self.metagraph.C[i]),
                    }
                )
        return miners

    def select_miners(self, k: int = 3, strategy: str = "top_stake") -> List[int]:
        """
        Select miners to query based on a strategy.

        Args:
            k: Number of miners to select
            strategy: Selection strategy ("top_stake", "top_trust", "random", "all")

        Returns:
            List of miner UIDs
        """
        available_miners = [
            i for i, axon in enumerate(self.metagraph.axons) if axon.is_serving
        ]

        if not available_miners:
            raise ValueError("No available miners found in the subnet")

        if strategy == "all":
            return available_miners

        if strategy == "random":
            import random

            return random.sample(available_miners, min(k, len(available_miners)))

        elif strategy == "top_stake":
            # Sort by stake (highest first)
            sorted_miners = sorted(
                available_miners, key=lambda i: float(self.metagraph.S[i]), reverse=True
            )

        elif strategy == "top_trust":
            # Sort by trust (highest first)
            sorted_miners = sorted(
                available_miners, key=lambda i: float(self.metagraph.T[i]), reverse=True
            )

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        return sorted_miners[:k]

    async def process_image(
        self,
        image_input: Union[str, Path, Image.Image],
        miners: Optional[List[int]] = None,
        timeout: float = 30.0,
    ) -> Dict:
        """
        Process an image through the OCR subnet.

        Args:
            image_input: Path to image file, or PIL Image object
            miners: List of miner UIDs to query (if None, selects automatically)
            timeout: Request timeout in seconds

        Returns:
            Dictionary containing OCR results and metadata
        """
        try:
            # Convert image to base64
            print("🖼️  Converting image to base64...")
            base64_image = self._convert_to_base64(image_input)

            # Select miners if not provided
            if miners is None:
                miners = self.select_miners(k=3, strategy="top_stake")

            if not miners:
                raise ValueError("No miners available")

            print(f"📡 Sending OCR request to {len(miners)} miners...")

            # Create OCR synapse
            synapse = OCRSynapse(base64_image=base64_image)

            # Query miners
            responses = await self.dendrite(
                axons=[self.metagraph.axons[uid] for uid in miners],
                synapse=synapse,
                deserialize=False,
                timeout=timeout,
            )

            # Process responses
            results = {
                "success": False,
                "ocr_data": [],
                "responses": [],
                "metadata": {
                    "miners_queried": len(miners),
                    "miners_responded": 0,
                    "average_processing_time": 0,
                },
            }

            valid_responses = []
            total_time = 0

            for i, response in enumerate(responses):
                miner_uid = miners[i]

                response_data = {
                    "miner_uid": miner_uid,
                    "success": response is not None
                    and hasattr(response, "response")
                    and response.response is not None,
                    "processing_time": getattr(response, "time_elapsed", 0),
                    "ocr_data": [],
                }

                if response_data["success"]:
                    response_data["ocr_data"] = response.response
                    valid_responses.append(response.response)
                    total_time += response_data["processing_time"]
                    results["metadata"]["miners_responded"] += 1

                results["responses"].append(response_data)

            # Use the best response (could implement more sophisticated consensus)
            if valid_responses:
                results["success"] = True
                results["ocr_data"] = valid_responses[0]  # Use first valid response
                results["metadata"]["average_processing_time"] = total_time / len(
                    valid_responses
                )

                print(f"✅ OCR completed successfully!")
                print(f"📄 Extracted {len(results['ocr_data'])} text elements")
            else:
                print("❌ No valid responses received from miners")

            return results

        except Exception as e:
            print(f"❌ Error processing image: {e}")
            return {"success": False, "error": str(e), "ocr_data": [], "responses": []}

    def extract_text(self, ocr_data: List[Dict]) -> str:
        """
        Extract plain text from OCR data.

        Args:
            ocr_data: OCR results from process_image

        Returns:
            Plain text string
        """
        if not ocr_data:
            return ""

        # Sort by position (top to bottom, left to right)
        sorted_data = sorted(
            ocr_data, key=lambda x: (x["position"][1], x["position"][0])
        )

        return "\n".join([item["text"] for item in sorted_data])

    def export_results(self, results: Dict, output_path: Union[str, Path]):
        """
        Export OCR results to a file.

        Args:
            results: Results from process_image
            output_path: Path to save the results
        """
        import json

        output_path = Path(output_path)

        # Determine format based on file extension
        if output_path.suffix.lower() == ".json":
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)

        elif output_path.suffix.lower() == ".txt":
            text = self.extract_text(results.get("ocr_data", []))
            with open(output_path, "w") as f:
                f.write(text)

        else:
            raise ValueError("Supported formats: .json, .txt")

        print(f"💾 Results saved to {output_path}")

    def generate_output_image(
        self,
        original_image: Union[str, Path, Image.Image],
        ocr_data: List[Dict],
        output_path: Union[str, Path],
        box_color: str = "red",
        box_width: int = 2,
        show_text: bool = True,
        text_color: str = "blue",
        font_size: int = 12,
    ):
        """
        Generate an output image with bounding boxes drawn around detected text.

        Args:
            original_image: Path to original image file, or PIL Image object
            ocr_data: OCR results containing position and text data
            output_path: Path to save the output image
            box_color: Color of bounding boxes (default: "red")
            box_width: Width of bounding box lines (default: 2)
            show_text: Whether to show text labels above boxes (default: True)
            text_color: Color of text labels (default: "blue")
            font_size: Font size for text labels (default: 12)
        """
        try:
            # Load the original image
            if isinstance(original_image, (str, Path)):
                original_image = Path(original_image)

                if original_image.suffix.lower() == ".pdf":
                    # Convert PDF to image
                    doc = fitz.open(original_image)
                    page = doc[0]  # Get first page
                    mat = fitz.Matrix(2.0, 2.0)  # Higher resolution
                    pix = page.get_pixmap(matrix=mat)
                    img_data = pix.tobytes("ppm")
                    img = Image.open(io.BytesIO(img_data))
                    doc.close()
                else:
                    img = Image.open(original_image)
            elif isinstance(original_image, Image.Image):
                img = original_image.copy()
            else:
                raise ValueError("Invalid image input type")

            # Convert to RGB if necessary
            if img.mode != "RGB":
                img = img.convert("RGB")

            # Create drawing context
            draw = ImageDraw.Draw(img)

            # Try to load a font
            try:
                font = ImageFont.truetype("arial.ttf", font_size)
            except (OSError, IOError):
                try:
                    font = ImageFont.truetype(
                        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size
                    )
                except (OSError, IOError):
                    font = ImageFont.load_default()

            # Draw bounding boxes and text
            for item in ocr_data:
                if "position" not in item or "text" not in item:
                    continue

                # Extract coordinates
                x1, y1, x2, y2 = item["position"]
                text = item["text"]

                # Draw bounding box
                draw.rectangle([x1, y1, x2, y2], outline=box_color, width=box_width)

                # Draw text label if requested
                if show_text and text.strip():
                    # Position text slightly above the box
                    text_y = max(0, y1 - font_size - 2)

                    # Get text size to draw background
                    try:
                        bbox = draw.textbbox((x1, text_y), text, font=font)
                        text_width = bbox[2] - bbox[0]
                        text_height = bbox[3] - bbox[1]
                    except AttributeError:
                        # Fallback for older PIL versions
                        text_width, text_height = draw.textsize(text, font=font)

                    # Draw semi-transparent background for text
                    bg_color = "white"
                    draw.rectangle(
                        [x1, text_y, x1 + text_width + 4, text_y + text_height + 4],
                        fill=bg_color,
                        outline=text_color,
                        width=1,
                    )

                    # Draw text
                    draw.text((x1 + 2, text_y + 2), text, fill=text_color, font=font)

            # Save the output image
            output_path = Path(output_path)
            img.save(output_path)

            print(f"🖼️  Output image with bounding boxes saved to {output_path}")

        except Exception as e:
            print(f"❌ Error generating output image: {e}")
            raise

    async def process_and_visualize(
        self,
        image_input: Union[str, Path, Image.Image],
        output_image_path: Union[str, Path],
        miners: Optional[List[int]] = None,
        timeout: float = 30.0,
        box_color: str = "red",
        box_width: int = 2,
        show_text: bool = True,
        text_color: str = "blue",
        font_size: int = 12,
    ) -> Dict:
        """
        Process an image through OCR and generate output with bounding boxes in one step.

        Args:
            image_input: Path to image file, or PIL Image object
            output_image_path: Path to save the output image with bounding boxes
            miners: List of miner UIDs to query (if None, selects automatically)
            timeout: Request timeout in seconds
            box_color: Color of bounding boxes (default: "red")
            box_width: Width of bounding box lines (default: 2)
            show_text: Whether to show text labels above boxes (default: True)
            text_color: Color of text labels (default: "blue")
            font_size: Font size for text labels (default: 12)

        Returns:
            Dictionary containing OCR results and metadata
        """
        # Process the image
        results = await self.process_image(image_input, miners, timeout)

        # Generate visualization if OCR was successful
        if results["success"] and results["ocr_data"]:
            self.generate_output_image(
                original_image=image_input,
                ocr_data=results["ocr_data"],
                output_path=output_image_path,
                box_color=box_color,
                box_width=box_width,
                show_text=show_text,
                text_color=text_color,
                font_size=font_size,
            )

        return results


async def main():
    """Example usage of the OCR client."""
    parser = argparse.ArgumentParser(description="OCR Subnet Client")
    parser.add_argument("--image_path", help="Path to image or PDF file")
    parser.add_argument("--wallet-name", default="default", help="Wallet name")
    parser.add_argument("--wallet-hotkey", default="default", help="Wallet hotkey")
    parser.add_argument("--network", default="test", help="Network (test/main/local)")
    parser.add_argument("--netuid", type=int, default=1, help="Subnet UID")
    parser.add_argument("--output", help="Output file path (optional)")
    parser.add_argument("--timeout", type=float, default=30.0, help="Request timeout")

    # Bounding box visualization options
    parser.add_argument(
        "--output-image", help="Path to save output image with bounding boxes"
    )
    parser.add_argument(
        "--box-color", default="red", help="Color of bounding boxes (default: red)"
    )
    parser.add_argument(
        "--box-width",
        type=int,
        default=2,
        help="Width of bounding box lines (default: 2)",
    )
    parser.add_argument(
        "--show-text",
        action="store_true",
        default=True,
        help="Show text labels above boxes",
    )
    parser.add_argument(
        "--no-text", action="store_true", help="Don't show text labels above boxes"
    )
    parser.add_argument(
        "--text-color", default="blue", help="Color of text labels (default: blue)"
    )
    parser.add_argument(
        "--font-size",
        type=int,
        default=12,
        help="Font size for text labels (default: 12)",
    )

    args = parser.parse_args()

    try:
        # Create client
        client = OCRClient(
            wallet_name=args.wallet_name,
            wallet_hotkey=args.wallet_hotkey,
            network=args.network,
            netuid=args.netuid,
        )

        # Show available miners
        miners = client.get_available_miners()
        print(f"\n📋 Available miners: {len(miners)}")
        for miner in miners[:5]:  # Show top 5
            print(
                f"  UID {miner['uid']}: {miner['ip']}:{miner['port']} (stake: {miner['stake']:.2f})"
            )

        # Process image
        print(f"\n🔍 Processing image: {args.image_path}")
        results = await client.process_image(args.image_path, timeout=args.timeout)

        if results["success"]:
            # Print extracted text
            text = client.extract_text(results["ocr_data"])
            print(f"\n📝 Extracted text:\n{text}")

            # Save results if output path specified
            if args.output:
                client.export_results(results, args.output)

            # Generate output image with bounding boxes if requested
            if args.output_image:
                show_text = args.show_text and not args.no_text
                client.generate_output_image(
                    original_image=args.image_path,
                    ocr_data=results["ocr_data"],
                    output_path=args.output_image,
                    box_color=args.box_color,
                    box_width=args.box_width,
                    show_text=show_text,
                    text_color=args.text_color,
                    font_size=args.font_size,
                )
        else:
            print(f"❌ OCR failed: {results.get('error', 'Unknown error')}")

    except KeyboardInterrupt:
        print("\n👋 Interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")


# Example usage for generating images with bounding boxes:
#
# 1. Basic usage with default settings:
#    python main.py --image_path sample.jpg --output-image output_with_boxes.jpg
#
# 2. Customize bounding box appearance:
#    python main.py --image_path sample.pdf \
#                   --output-image output_with_boxes.png \
#                   --box-color green \
#                   --box-width 3 \
#                   --text-color red \
#                   --font-size 14
#
# 3. Only show bounding boxes without text labels:
#    python main.py --image_path sample.jpg \
#                   --output-image output_boxes_only.jpg \
#                   --no-text
#
# 4. Save both text results and visualization:
#    python main.py --image_path sample.pdf \
#                   --output results.json \
#                   --output-image visualization.jpg


if __name__ == "__main__":
    asyncio.run(main())
