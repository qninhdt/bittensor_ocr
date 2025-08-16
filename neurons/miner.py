# The MIT License (MIT)
# Copyright © 2023 Yuma Rao

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the “Software”), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

import time
import typing
import bittensor as bt
import pytesseract

# Bittensor OCR Miner
import ocr_subnet

# import base miner class which takes care of most of the boilerplate
from ocr_subnet.base.miner import BaseMinerNeuron


class Miner(BaseMinerNeuron):
    """
    OCR miner neuron class. You may also want to override the blacklist and priority functions according to your needs.

    This class inherits from the BaseMinerNeuron class, which in turn inherits from BaseNeuron. The BaseNeuron class takes care of routine tasks such as setting up wallet, subtensor, metagraph, logging directory, parsing config, etc. You can override any of the methods in BaseNeuron if you need to customize the behavior.

    This class provides reasonable default behavior for a miner such as blacklisting unrecognized hotkeys, prioritizing requests based on stake, and forwarding requests to the forward function. If you need to define custom
    """

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)

        # Enhanced initialization logging
        bt.logging.info("=" * 60)
        bt.logging.info("🔧 MINER INITIALIZATION")
        bt.logging.info("=" * 60)
        bt.logging.info(f"📦 Pytesseract version: {pytesseract.__version__}")
        bt.logging.info(f"🔍 Tesseract version: {pytesseract.get_tesseract_version()}")
        bt.logging.info("✅ Miner initialized successfully")
        bt.logging.info("=" * 60)

    def _format_response_summary(self, response):
        """Format response summary for better readability"""
        if not response:
            return "📭 No text detected"

        total_chars = sum(len(item.get("text", "")) for item in response)
        text_preview = []
        for item in response[:3]:  # Show first 3 items
            text = item.get("text", "").strip()
            if text:
                preview = text if len(text) <= 30 else text[:27] + "..."
                text_preview.append(f"'{preview}'")

        summary = f"📊 Detected {len(response)} sections, {total_chars} characters"
        if text_preview:
            summary += f"\n   📝 Preview: {', '.join(text_preview)}"
            if len(response) > 3:
                summary += f" ... (+{len(response)-3} more)"

        return summary

    def _format_detailed_response(self, response):
        """Format detailed response for logging"""
        if not response:
            return "No data extracted"

        output = []
        output.append("📋 DETAILED OCR RESULTS:")
        output.append("-" * 50)

        for i, item in enumerate(response, 1):
            pos = item.get("position", [0, 0, 0, 0])
            text = item.get("text", "").strip()

            output.append(f"Section {i:2d}:")
            output.append(
                f"  📍 Position: [{pos[0]:3d}, {pos[1]:3d}, {pos[2]:3d}, {pos[3]:3d}]"
            )
            output.append(f"  📏 Size: {pos[2]-pos[0]:3d}×{pos[3]-pos[1]:3d}px")
            output.append(f"  📝 Text: '{text}'")
            output.append("")

        return "\n".join(output)

    async def forward(
        self, synapse: ocr_subnet.protocol.OCRSynapse
    ) -> ocr_subnet.protocol.OCRSynapse:
        """
        Processes the incoming OCR synapse and attaches the response to the synapse.

        Args:
            synapse (ocr_subnet.protocol.OCRSynapse): The synapse object containing the image data.

        Returns:
            ocr_subnet.protocol.OCRSynapse: The synapse object with the 'response' field set to the extracted data.

        """
        bt.logging.info("🚀 Processing OCR request...")
        start_time = time.time()

        try:
            # Get image data
            image = ocr_subnet.utils.image.deserialize(
                base64_string=synapse.base64_image
            )
            bt.logging.info(
                f"📷 Image loaded: {image.size if hasattr(image, 'size') else 'unknown size'}"
            )

            # Use pytesseract to get the data
            data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)

            response = []
            filtered_count = 0

            for i in range(len(data["text"])):
                if data["text"][i].strip() != "":  # This filters out empty text results
                    x1, y1, width, height = (
                        data["left"][i],
                        data["top"][i],
                        data["width"][i],
                        data["height"][i],
                    )
                    if (
                        width * height < 10
                    ):  # This filters out small boxes (likely noise)
                        filtered_count += 1
                        continue

                    x2, y2 = x1 + width, y1 + height

                    # Here we don't have font information, so we'll omit that.
                    # Pytesseract does not extract font family or size information.
                    entry = {"position": [x1, y1, x2, y2], "text": data["text"][i]}
                    response.append(entry)

            # Merge together words into sections, which are on the same line (same y value) and are close together (small distance in x)
            response = ocr_subnet.utils.process.group_and_merge_boxes(response)

            # Sort sections by y, then sort by x so that they read left to right and top to bottom
            response = sorted(
                response, key=lambda item: (item["position"][1], item["position"][0])
            )

            # Attach response to synapse and return it.
            synapse.response = response

            # Enhanced logging
            processing_time = time.time() - start_time
            bt.logging.info("✅ OCR Processing completed!")
            bt.logging.info(f"⏱️  Processing time: {processing_time:.2f}s")
            if filtered_count > 0:
                bt.logging.info(f"🗑️  Filtered out {filtered_count} noise elements")

            # Summary logging
            bt.logging.info(self._format_response_summary(response))

            # Detailed logging (only if there are results and not too many)
            if response and len(response) <= 10:
                bt.logging.debug(self._format_detailed_response(response))
            elif len(response) > 10:
                bt.logging.info(
                    f"📋 Full results available (too many to display: {len(response)} sections)"
                )

        except Exception as e:
            bt.logging.error(f"❌ Error processing OCR request: {str(e)}")
            synapse.response = []

        return synapse

    async def blacklist(
        self, synapse: ocr_subnet.protocol.OCRSynapse
    ) -> typing.Tuple[bool, str]:
        """
        Determines whether an incoming request should be blacklisted and thus ignored. Your implementation should
        define the logic for blacklisting requests based on your needs and desired security parameters.

        Blacklist runs before the synapse data has been deserialized (i.e. before synapse.data is available).
        The synapse is instead contructed via the headers of the request. It is important to blacklist
        requests before they are deserialized to avoid wasting resources on requests that will be ignored.

        Args:
            synapse (template.protocol.OCRSynapse): A synapse object constructed from the headers of the incoming request.

        Returns:
            Tuple[bool, str]: A tuple containing a boolean indicating whether the synapse's hotkey is blacklisted,
                            and a string providing the reason for the decision.

        This function is a security measure to prevent resource wastage on undesired requests. It should be enhanced
        to include checks against the metagraph for entity registration, validator status, and sufficient stake
        before deserialization of synapse data to minimize processing overhead.

        Example blacklist logic:
        - Reject if the hotkey is not a registered entity within the metagraph.
        - Consider blacklisting entities that are not validators or have insufficient stake.

        In practice it would be wise to blacklist requests from entities that are not validators, or do not have
        enough stake. This can be checked via metagraph.S and metagraph.validator_permit. You can always attain
        the uid of the sender via a metagraph.hotkeys.index( synapse.dendrite.hotkey ) call.

        Otherwise, allow the request to be processed further.
        """
        # TODO(developer): Define how miners should blacklist requests.
        if synapse.dendrite.hotkey not in self.metagraph.hotkeys:
            # Ignore requests from unrecognized entities.
            bt.logging.warning(
                f"🚫 Blacklisting unrecognized hotkey: {synapse.dendrite.hotkey[:10]}..."
            )
            return True, "Unrecognized hotkey"

        bt.logging.trace(
            f"✅ Accepting request from recognized hotkey: {synapse.dendrite.hotkey[:10]}..."
        )
        return False, "Hotkey recognized!"

    async def priority(self, synapse: ocr_subnet.protocol.OCRSynapse) -> float:
        """
        The priority function determines the order in which requests are handled. More valuable or higher-priority
        requests are processed before others. You should design your own priority mechanism with care.

        This implementation assigns priority to incoming requests based on the calling entity's stake in the metagraph.

        Args:
            synapse (template.protocol.OCRSynapse): The synapse object that contains metadata about the incoming request.

        Returns:
            float: A priority score derived from the stake of the calling entity.

        Miners may recieve messages from multiple entities at once. This function determines which request should be
        processed first. Higher values indicate that the request should be processed first. Lower values indicate
        that the request should be processed later.

        Example priority logic:
        - A higher stake results in a higher priority value.
        """
        # TODO(developer): Define how miners should prioritize requests.
        caller_uid = self.metagraph.hotkeys.index(
            synapse.dendrite.hotkey
        )  # Get the caller index.
        priority = float(
            self.metagraph.S[caller_uid]
        )  # Return the stake as the priority.
        bt.logging.trace(
            f"🎯 Priority for {synapse.dendrite.hotkey[:10]}...: {priority:.4f}"
        )
        return priority


# This is the main function, which runs the miner.
if __name__ == "__main__":
    with Miner() as miner:
        bt.logging.info("🚀 Starting OCR Miner...")
        bt.logging.info("=" * 60)
        while True:
            bt.logging.info(f"⏰ Miner running... {time.strftime('%Y-%m-%d %H:%M:%S')}")
            time.sleep(20)
