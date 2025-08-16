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

import os
import time
import hashlib
import bittensor as bt

import ocr_subnet

# import base validator class which takes care of most of the boilerplate
from ocr_subnet.base.validator import BaseValidatorNeuron


class Validator(BaseValidatorNeuron):
    """
    OCR validator neuron class.

    This class inherits from the BaseValidatorNeuron class, which in turn inherits from BaseNeuron. The BaseNeuron class takes care of routine tasks such as setting up wallet, subtensor, metagraph, logging directory, parsing config, etc. You can override any of the methods in BaseNeuron if you need to customize the behavior.

    This class provides reasonable default behavior for a validator such as keeping a moving average of the scores of the miners and using them to set weights at the end of each epoch. Additionally, the scores are reset for new hotkeys at the end of each epoch.
    """

    def __init__(self, config=None):
        super(Validator, self).__init__(config=config)

        # Enhanced initialization logging
        bt.logging.info("=" * 70)
        bt.logging.info("🔍 VALIDATOR INITIALIZATION")
        bt.logging.info("=" * 70)
        bt.logging.info("load_state()")
        self.load_state()

        self.image_dir = "./data/images/"
        if not os.path.exists(self.image_dir):
            os.makedirs(self.image_dir)
            bt.logging.info(f"📁 Created image directory: {self.image_dir}")
        else:
            bt.logging.info(f"📁 Using image directory: {self.image_dir}")

        bt.logging.info("✅ Validator initialized successfully")
        bt.logging.info("=" * 70)

    def _format_miner_table(self, miner_uids, responses, rewards):
        """Format miner results in a nice table"""
        if not miner_uids:
            return "📭 No miners available"

        table = []
        table.append("🏆 MINER PERFORMANCE RESULTS")
        table.append("=" * 80)
        table.append(
            f"{'UID':>4} | {'Hotkey':>12} | {'Status':>10} | {'Reward':>8} | {'Response Quality':>15}"
        )
        table.append("-" * 80)

        for i, uid in enumerate(miner_uids):
            hotkey = (
                self.metagraph.hotkeys[uid][:10] + "..."
                if len(self.metagraph.hotkeys[uid]) > 10
                else self.metagraph.hotkeys[uid]
            )

            if i < len(responses) and responses[i] is not None:
                response = responses[i]
                if hasattr(response, "response") and response.response:
                    sections = len(response.response)
                    status = f"✅ Active"
                    quality = f"{sections} sections"
                else:
                    status = f"❌ No data"
                    quality = "Empty response"
            else:
                status = f"⚠️  Timeout"
                quality = "No response"

            reward_val = rewards[i].item() if i < len(rewards) else 0.0
            reward_str = f"{reward_val:.4f}"

            # Color coding based on reward
            if reward_val > 0.8:
                status_icon = "🥇"
            elif reward_val > 0.6:
                status_icon = "🥈"
            elif reward_val > 0.4:
                status_icon = "🥉"
            else:
                status_icon = "❌"

            table.append(
                f"{uid:4d} | {hotkey:>12} | {status:>10} | {reward_str:>8} | {quality:>15} {status_icon}"
            )

        table.append("-" * 80)

        # Summary statistics
        if len(rewards) > 0:
            avg_reward = rewards.mean().item()
            max_reward = rewards.max().item()
            min_reward = rewards.min().item()
            active_miners = sum(1 for r in rewards if r > 0)

            table.append(f"📊 SUMMARY: {active_miners}/{len(miner_uids)} active miners")
            table.append(
                f"   Average: {avg_reward:.4f} | Max: {max_reward:.4f} | Min: {min_reward:.4f}"
            )

        return "\n".join(table)

    def _format_challenge_info(self, filename, image_data):
        """Format challenge information"""
        info = []
        info.append("🎯 CHALLENGE GENERATED")
        info.append("-" * 50)
        info.append(f"📄 File: {filename}.pdf")

        if "labels" in image_data:
            labels = image_data["labels"]
            total_text = sum(len(label.get("text", "")) for label in labels)
            info.append(
                f"📊 Ground Truth: {len(labels)} sections, {total_text} characters"
            )

            # Show sample text from labels
            sample_texts = []
            for label in labels[:3]:
                text = label.get("text", "").strip()
                if text:
                    preview = text if len(text) <= 25 else text[:22] + "..."
                    sample_texts.append(f"'{preview}'")

            if sample_texts:
                info.append(f"📝 Sample text: {', '.join(sample_texts)}")
                if len(labels) > 3:
                    info.append(f"   ... and {len(labels)-3} more sections")

        return "\n".join(info)

    def _format_step_header(self, step_num, block_num):
        """Format step header with timestamp"""
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        return f"""🔍 VALIDATOR STEP #{step_num:<4} | Block: {block_num:<8} | {timestamp:<19}"""

    async def forward(self):
        """
        The forward function is called by the validator every time step.

        It consists of 3 important steps:
        - Generate a challenge for the miners (in this case it creates a synthetic invoice image)
        - Query the miners with the challenge
        - Score the responses from the miners

        Args:
            self (:obj:`bittensor.neuron.Neuron`): The neuron object which contains all the necessary state for the validator.

        """
        # Enhanced step logging
        bt.logging.info(self._format_step_header(self.step, self.block))

        # get all miners
        miner_uids = [
            i for i, axon in enumerate(self.metagraph.axons) if axon.is_serving
        ]
        bt.logging.info(f"🔍 Found {len(miner_uids)} active miners: {miner_uids}")

        if not miner_uids:
            bt.logging.warning("⚠️  No active miners found. Skipping this round.")
            return

        # make a hash from the timestamp
        filename = hashlib.md5(str(time.time()).encode()).hexdigest()

        bt.logging.info("🎲 Generating synthetic invoice challenge...")
        start_time = time.time()

        # Create a random image and load it.
        image_data = ocr_subnet.validator.generate.invoice(
            path=os.path.join(self.image_dir, f"{filename}.pdf"), corrupt=True
        )

        generation_time = time.time() - start_time
        bt.logging.info(f"✅ Challenge generated in {generation_time:.2f}s")
        bt.logging.info(self._format_challenge_info(filename, image_data))

        # Create synapse object to send to the miner and attach the image.
        synapse = ocr_subnet.protocol.OCRSynapse(
            base64_image=image_data["base64_image"]
        )

        bt.logging.info(f"🚀 Querying {len(miner_uids)} miners...")
        query_start_time = time.time()

        # The dendrite client queries the network.
        responses = await self.dendrite(
            # Send the query to selected miner axons in the network.
            axons=[self.metagraph.axons[uid] for uid in miner_uids],
            # Pass the synapse to the miner.
            synapse=synapse,
            # Do not deserialize the response so that we have access to the raw response.
            deserialize=False,
        )

        query_time = time.time() - query_start_time
        bt.logging.info(f"📨 Received responses in {query_time:.2f}s")

        # Quick response summary
        response_summary = []
        for i, response in enumerate(responses):
            if response and hasattr(response, "response") and response.response:
                response_summary.append(
                    f"UID {miner_uids[i]}: {len(response.response)} sections"
                )
            else:
                response_summary.append(f"UID {miner_uids[i]}: No data")

        bt.logging.info("📋 Response Summary:")
        for summary in response_summary:
            bt.logging.info(f"   {summary}")

        bt.logging.info("🧮 Computing rewards...")
        reward_start_time = time.time()

        rewards = ocr_subnet.validator.reward.get_rewards(
            self, labels=image_data["labels"], responses=responses
        )

        reward_time = time.time() - reward_start_time
        bt.logging.info(f"✅ Rewards computed in {reward_time:.2f}s")

        # Enhanced results display
        bt.logging.info(self._format_miner_table(miner_uids, responses, rewards))

        # Update the scores based on the rewards. You may want to define your own update_scores function for custom behavior.
        bt.logging.info("📈 Updating miner scores...")
        self.update_scores(rewards, miner_uids)

        bt.logging.info("✅ Validation round completed successfully!")
        bt.logging.info("=" * 80)


# The main function parses the configuration and runs the validator.
if __name__ == "__main__":
    with Validator() as validator:
        bt.logging.info("🚀 Starting OCR Validator...")
        bt.logging.info("=" * 70)
        while True:
            current_time = time.strftime("%Y-%m-%d %H:%M:%S")
            bt.logging.info(f"⏰ Validator running... {current_time}")
            bt.logging.info(
                f"📊 Current step: {validator.step} | Block: {validator.block}"
            )
            time.sleep(20)
