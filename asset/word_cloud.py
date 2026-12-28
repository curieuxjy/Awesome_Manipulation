import re
from collections import Counter
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Stopwords to exclude common words from the word cloud
stopwords = set([
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "as", "at", "be", "because", 
    "been", "before", "being", "below", "between", "both", "but", "by", "could", "did", "do", "does", "doing", "down", "during", 
    "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "he'd", "he'll", "he's", "her", "here", "here's",
    "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "it", 
    "it's", "its", "itself", "let's", "me", "more", "most", "my", "myself", "nor", "of", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "she", "she'd", "she'll", "she's", "should", "so", "some", "such", "than",
    "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there", "there's", "these", "they", "they'd", "they'll",
    "they're", "they've", "this", "those", "through", "to", "too", "under", "until", "up", "very", "via", "was", "we", "we'd", "we'll", "we're",
    "we've", "were", "what", "what's", "when", "when's", "where", "where's", "which", "while", "who", "who's", "whom", "why", "why's",
    "with", "would", "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves", "using", 
    # common words in the context of these papers, not informative for the word cloud
    "manipulation", "learning", "robot", "robots", "robotic", "robotics", "dexterous", "dexterity",
    # generic title words
    "towards", "framework", "system", "systems", "approach", "method",
    # leftovers after removing digits/symbols (e.g. "3D" -> "d", "1,000" -> "")
    "d", ""
])

# Merge variants of the same keyword into one label
synonyms = {
    "policies": "policy",
    "models": "model",
    "hands": "hand",
    "grasping": "grasp", "grasps": "grasp",
    "objects": "object",
    "sensors": "sensor",
    "videos": "video",
    "demonstrations": "demonstration",
    "simtoreal": "sim2real", "simreal": "sim2real",
    "visionlanguageaction": "VLA", "vla": "VLA",
    "reinforcement": "RL", "rl": "RL",
}

# 1. Get the paper list from the user
# papers_input = input("Please provide the list of papers:\n")
papers_input = """

- [3D deformable surface reconstruction from visual and tactile input with geometric prior](https://shanluo.github.io/ViTacWorkshops/assets/accepted_paper/pdf/14.pdf)
- [A Durable Vision-Based Tactile Fingertip for Robotic Manipulation](https://arxiv.org/abs/2608.24242)
- [A Minimalist Retargeting-Guided Reinforcement Learning Recipe for Dexterous Manipulation](https://arxiv.org/abs/2607.11874)
- [A Robust Shear-Based Optical Tactile Sensor for Quadruped-Mounted Manipulation](https://shanluo.github.io/ViTacWorkshops/assets/accepted_paper/pdf/20.pdf)
- [A Sensorless, Inherently Compliant Anthropomorphic Musculoskeletal Hand Driven by Electrohydraulic Actuators](https://arxiv.org/abs/2603.24357)
- [ADEPT: Accelerating Dexterity via Pre-Training and Post-Training using Reinforcement Learning](https://arxiv.org/abs/2608.19182)
- [Agentic Geometric Perception](https://arxiv.org/abs/2612.06322)
- [Agentic World Action Models](https://arxiv.org/abs/2610.30136)
- [AHEAD: Anticipatory Hand-Driven Teleoperation via Human Intent Prediction](https://arxiv.org/abs/2607.15172)
- [Alloy: A Multi-Material Physics Engine for Robot Learning](https://arxiv.org/abs/2611.16312)
- [ASPIRE: Agentic /Skills Discovery for Robotics](https://arxiv.org/abs/2607.00272)
- [AthenaZero: A low-inertia, bimanual robot for dynamic manipulation](https://arxiv.org/abs/2609.19194)
- [AutoDex: An Automated Real-World System for Dexterous Grasping Data Collection](https://arxiv.org/abs/2606.23689)
- [Automatic Physically-Based Sim2Real for Tactile Images through Differentiable Path-Tracing Rendering](https://shanluo.github.io/ViTacWorkshops/assets/accepted_paper/pdf/16.pdf)
- [Beyond Binary: Sim-to-Real Dexterous Manipulation with Physics-Grounded Contact Representation](https://arxiv.org/abs/2605.28812)
- [BiDexGrasp: Coordinated Bimanual Dexterous Grasps across Object Geometries and Sizes](https://arxiv.org/abs/2604.06589)
- [Blind Dexterous Grasping via Real2Sim2Real Tactile Policy Learning](https://arxiv.org/abs/2606.11767)
- [Characterisation of a Monolithic 3D-printed Tactile Sensor Using an SSIM-based Analysis](https://shanluo.github.io/ViTacWorkshops/assets/accepted_paper/pdf/12.pdf)
- [Chronos Policy: Learning Robot Policies on Physical Time](https://arxiv.org/abs/2610.13929)
- [Combining Constrained Sampling and Reinforcement Learning for Manipulation](https://arxiv.org/abs/2602.08557)
- [CompliantVLA-adaptor: VLM-Guided Variable Impedance Action for Safe Contact-Rich Manipulation](https://arxiv.org/abs/2601.15541)
- [Contact-Grounded Policy: Dexterous Visuotactile Policy with Generative Contact Grounding](https://arxiv.org/abs/2603.05687)
- [Contact-Guided Exploration for Non-Prehensile Locomanipulation with Multi-Critic RL](https://arxiv.org/abs/2608.28140)
- [Cosmos Policy: Fine-Tuning Video Models for Visuomotor Control and Planning](https://arxiv.org/abs/2601.16163)
- [Cross-Embodiment Robot Manipulation via a Unified Hand Action Space](https://arxiv.org/abs/2607.03570)
- [Cross-Hand Latent Representation for Vision-Language-Action Models](https://arxiv.org/abs/2603.10158)
- [cuArms: GPU-Accelerated Conflict-Based Planning for Multi-Arm Manipulation](https://arxiv.org/abs/2610.36250)
- [D2PPO: Diffusion Policy Policy Optimization with Dispersive Loss](https://arxiv.org/abs/2508.02644)
- [DeFM: Learning Foundation Representations from Depth for Robotics](https://arxiv.org/abs/2601.18923)
- [DexEXO: A Wearability-First Dexterous Exoskeleton for Operator-Agnostic Demonstration and Learning](https://arxiv.org/abs/2603.17323)
- [DexJoCo: A Benchmark and Toolkit for Task-Oriented Dexterous Manipulation on MuJoCo](https://arxiv.org/abs/2605.16257)
- [DexNDM: Closing the Reality Gap for Dexterous In-Hand Rotation via Joint-Wise Neural Dynamics Model](https://arxiv.org/abs/2510.08556)
- [DexOAK: Object-Aware Kinematic Retargeting](https://arxiv.org/abs/2610.26762)
- [DexTacWAM: A Visuo-Tactile World-Action Model for Dexterous Manipulation](https://arxiv.org/abs/2609.24976)
- [DexTaG: Tactile-as-Guidance in Reinforcement Learning for Dexterous Manipulation](https://arxiv.org/abs/2609.33882)
- [DextER: Language-driven Dexterous Grasp Generation with Embodied Reasoning](https://arxiv.org/abs/2601.16046)
- [Dexterous Robot Manipulation from Human Demonstrations via Contact-Anchored Retargeting and Residual Policy Learning](https://arxiv.org/abs/2609.24093)
- [DexTwist: Dexterous Hand Retargeting for Twist Motion via Mixed Reality-based Teleoperation](https://arxiv.org/abs/2605.12182)
- [DiPLO: Self-distilled Diffusion Planning for Loco-manipulation](https://arxiv.org/abs/2610.24847)
- [Do as I Do: Dexterous Manipulation Data from Everyday Human Videos](https://arxiv.org/abs/2606.19333)
- [Dr. Grasp-RL: Diverse and Robust Dexterous Grasping via Reinforcement Learning](https://arxiv.org/abs/2611.29610)
- [DreamDojo: A Generalist Robot World Model from Large-Scale Human Videos](https://arxiv.org/abs/2602.06949)
- [EgoEngine: From Egocentric Human Videos to High-Fidelity Dexterous Robot Demonstrations](https://arxiv.org/abs/2606.12604)
- [EgoHumanoid: Unlocking In-the-Wild Loco-Manipulation with Robot-Free Egocentric Demonstration](https://arxiv.org/abs/2602.10106)
- [EgoScale: Scaling Dexterous Manipulation with Diverse Egocentric Human Data](https://arxiv.org/abs/2602.16710)
- [EgoVerse: An Egocentric Human Dataset for Robot Learning from Around the World](https://arxiv.org/abs/2604.07607)
- [EigenDEXplore: Structured Exploration for Dexterous Manipulation with Human Priors](https://arxiv.org/abs/2610.07681)
- [EleTac: Pneumatic Elephant Trunk-Inspired Soft Gripper with Vision-Based Tactile Sensing](https://shanluo.github.io/ViTacWorkshops/assets/accepted_paper/pdf/1.pdf)
- [EmbodiVerse: Benchmarking General Physical Intelligence for Open-World Embodiments](https://arxiv.org/abs/2612.04362)
- [Fast-WAM: Do World Action Models Need Test-time Future Imagination?](https://arxiv.org/abs/2603.16666)
- [FlashDexRetarget: Accelerating Dexterous Manipulation Data Generation through Multi-Motion Retargeting](https://arxiv.org/abs/2610.01849)
- [FlashSAC: Fast and Stable Off-Policy Reinforcement Learning for High-Dimensional Robot Control](https://arxiv.org/abs/2604.04539)
- [Flex-π: A Multi-Stream World-Action Model with Compute Flexibility](https://arxiv.org/abs/2608.10860)
- [Forget-Me-Not: Long-horizon Visual Memory for Humanoid Control with Large-Scale Reinforcement Learning](https://arxiv.org/abs/2612.12774)
- [From Grasps to Dexterity: Large-Scale Grasp Pretraining for Dexterous Manipulation](https://arxiv.org/abs/2606.30749)
- [FruitTouch: A Perceptive Gripper for Gentle and Scalable Fruit Harvesting](https://arxiv.org/abs/2602.18991)
- [FTP-1: A Generalist Foundation Tactile Policy Across Tactile Sensors for Contact-Rich Manipulation](https://arxiv.org/abs/2606.13102)
- [GaP: A Graph-as-Policy Multi-Agent Self-Learning Harness For Variational Automation Tasks](https://arxiv.org/abs/2607.05369)
- [GelSLAM: A Real-time, High-Fidelity, and Robust 3D Tactile SLAM System](https://arxiv.org/abs/2508.15990)
- [Gemini Robotics 2: Safety Evaluations](https://storage.googleapis.com/deepmind-media/gemini-robotics/Gemini-Robotics-2-Safety.pdf)
- [Generative Predictive Control: Flow Matching Policies for Dynamic and Difficult-to-Demonstrate Tasks](https://arxiv.org/abs/2502.13406)
- [GenHand: generalised human grasp kinematic retargeting](https://www.nature.com/articles/s44182-026-00076-1)
- [Genie Sim 3.0: A High-Fidelity Comprehensive Simulation Platform for Humanoid Robot](https://arxiv.org/abs/2601.02078)
- [GPT-6-Astra Understands Touch and Outperform Vision-Tactile-Language-Action Models](https://arxiv.org/abs/2610.28457)
- [Grip force regulation via low-dimensional incipient slip estimation](https://shanluo.github.io/ViTacWorkshops/assets/accepted_paper/pdf/11.pdf)
- [HandelBot: Real-World Piano Playing via Fast Adaptation of Dexterous Robot Policies](https://arxiv.org/abs/2603.12243)
- [HandMimicX: Learning Human-Like Dexterous Manipulation via an Object-Centric Policy from Egocentric Videos](https://arxiv.org/abs/2610.41336)
- [Hidden Variables Behind Real-Robot Data Quality: Lessons from Hundreds of Thousands of Hours](https://arxiv.org/abs/2611.22388)
- [Hierarchical Policy Learning for Dexterous Manipulation: Status and Future](https://arxiv.org/abs/2612.24999)
- [HiFun: a Hierarchical Framework for Efficient Functional Dexterous Manipulation Learning](https://arxiv.org/abs/2610.19518)
- [How to Peel with a Knife: Aligning Fine-Grained Manipulation with Human Preference](https://arxiv.org/abs/2603.03280)
- [HRDexDB: A 4D Dexterous Grasping Dataset Across Human and Multiple Robot Embodiments](https://arxiv.org/abs/2604.14944)
- [Hydra-0: Action Flow for Generalist World Modeling and Control](https://arxiv.org/abs/2608.18077)
- [HydroShear: Hydroelastic Shear Simulation for Tactile Sim-to-Real Reinforcement Learning](https://arxiv.org/abs/2603.00446)
- [Kamino: GPU-based Simulation of Rigid Multi-Body Physics with Kinematic Loops](https://arxiv.org/abs/2603.16536)
- [KaRMA: A Kinematic Metric for Fine Manipulation Ability in Robotic Hands](https://arxiv.org/abs/2605.15548)
- [Kilohertz-Safe: A Scalable Framework for Constrained Dexterous Retargeting](https://arxiv.org/abs/2603.29213)
- [KinDER: A Physical Reasoning Benchmark for Robot Learning and Planning](https://arxiv.org/abs/2604.25788)
- [Koala Gripper: Co-designing Robotic Grippers and Data-Capture Devices for Dexterous Manipulation Learning](https://arxiv.org/abs/2608.20546)
- [Learning Dexterous Grasping from Sparse Taxonomy Guidance](https://arxiv.org/abs/2604.04138)
- [Learning Dexterous Manipulation Skills from Imperfect Simulations](https://arxiv.org/abs/2512.02011)
- [Learning Dexterous Manipulation Using Contact Wrench Guidance From Human Demonstration](https://arxiv.org/abs/2607.00033)
- [Learning Heterogeneous Tactile Representations with Graph Neural Networks for Dexterous Manipulation](https://shanluo.github.io/ViTacWorkshops/assets/accepted_paper/pdf/5.pdf)
- [Learning In-Hand Object Reaching to General 6D Poses](https://arxiv.org/abs/2609.13761)
- [Learning Stable In-Grasp Manipulation in a Non-Dropping Action Space](https://arxiv.org/abs/2606.28196)
- [Learning to Act While Waiting: RL Finetuning of Generalist Robot Policies Under Inference Latency](https://arxiv.org/abs/2608.23831)
- [Learning to Fold: prizewinning solution at LeHome Challenge 2026 (1st place online, 2nd offline)](https://arxiv.org/abs/2606.27163)
- [Live Imitation: Robot Learning in Minutes](https://arxiv.org/abs/2612.16126)
- [Long-WAM: Scaling the Context of World-Action Models](https://arxiv.org/abs/2610.10528)
- [Low-Cost Gating-Based Vision and Proprioception Fusion for Object Property Classification](https://shanluo.github.io/ViTacWorkshops/assets/accepted_paper/pdf/8.pdf)
- [M-TaSA: Two-Phased Deep Predictive Learning of Multi-Fingertip Tactile Sensory Attenuation for In-Hand Grasp and Manipulation](https://arxiv.org/abs/2612.00827)
- [Mana: Dexterous Manipulation of Articulated Tools](https://arxiv.org/abs/2606.13677)
- [ManipulationNet: An Infrastructure for Benchmarking Real-World Robot Manipulation with Physical Skill Challenges and Embodied Multimodal Reasoning](https://arxiv.org/abs/2603.04363)
- [Metamorphysics: A GPU Physics Engine for Real2Sim2Real Robotics](https://arxiv.org/abs/2612.29337)
- [MoDeSuite: Robot Learning Task Suite for Benchmarking Mobile Manipulation with Deformable Objects](https://arxiv.org/abs/2507.21796)
- [MolmoAct2: Action Reasoning Models for Real-world Deployment](https://arxiv.org/abs/2605.02881)
- [Motus2: A Self-Evolving General World Model for Dexterous Manipulation](https://arxiv.org/abs/2608.30237)
- [Nerves of Plastic: A Transparent Approach To Distributed Tactile Sensing for Safer Robots](https://shanluo.github.io/ViTacWorkshops/assets/accepted_paper/pdf/9.pdf)
- [NestDex: Nested Policy Learning with Copilot Assisted Teleoperation for Dexterous Manipulation](https://arxiv.org/abs/2608.13362)
- [NeuralTouch: Neural Descriptors for Precise Sim-to-Real Tactile Robot Control](https://arxiv.org/abs/2510.20390)
- [NLiPsCalib: An Efficient Calibration Framework for High-Fidelity 3D Reconstruction of Curved Visuotactile Sensors](https://arxiv.org/abs/2603.09319)
- [Norm2Tex: Augmenting Visuo-Tactile Simulations with Texture](https://arxiv.org/abs/2609.25398)
- [OmniRetarget: Interaction-Preserving Data Generation for Humanoid Whole-Body Loco-Manipulation and Scene Interaction](https://arxiv.org/abs/2509.26633)
- [One-touch friction estimation at the onset of grasp](https://shanluo.github.io/ViTacWorkshops/assets/accepted_paper/pdf/10.pdf)
- [PanoTac: A Dense Three-Axis Tactile Sensor for Robust Touch-Centric Manipulation](https://arxiv.org/abs/2611.03520)
- [PhysVLA: Towards Physically-Grounded VLA for Embodied Robotic Manipulation](https://arxiv.org/abs/2606.13886)
- [Pixel2Catch: Multi-Agent Sim-to-Real Transfer for Agile Manipulation with a Single RGB Camera](https://arxiv.org/abs/2602.22733)
- [Play2Perfect: What Matters in Dexterous Play Pretraining for Precise Assembly?](https://arxiv.org/abs/2606.26428)
- [PlayPolicy: Dexterity from Supervised Play](https://arxiv.org/abs/2610.22340)
- [Pre-training Visual Dexterity in Simulation](https://arxiv.org/abs/2608.15917)
- [ProxyPose: 6-DoF Pose Tracking via Video-to-Video Translation](https://arxiv.org/abs/2607.06555)
- [PTLD: Sim-to-real Privileged Tactile Latent Distillation for Dexterous Manipulation](https://arxiv.org/abs/2603.04531)
- [Rapid On-Robot Learning for Dynamic Manipulation Skills: Robot Juggling](https://arxiv.org/abs/2608.26800)
- [RDA: Reward Design Agent for Reinforcement Learning](https://arxiv.org/abs/2606.01672)
- [Real-Time Simulation of Deformable Tactile Sensors and Objects in Robotic Grasping using Graph Neural Networks with Inductive Biases](https://shanluo.github.io/ViTacWorkshops/assets/accepted_paper/pdf/15.pdf)
- [REFINE-DP: Diffusion Policy Fine-tuning for Humanoid Loco-manipulation via Reinforcement Learning](https://arxiv.org/abs/2603.13707)
- [REVEAL: Agentic In-Hand Manipulation for Visual Exploration](https://arxiv.org/abs/2612.16866)
- [RF-Agent: Automated Reward Function Design via Language Agent Tree Search](https://arxiv.org/abs/2602.23876)
- [RL Token: Bootstrapping Online RL with Vision-Language-Action Models](https://arxiv.org/abs/2604.23073)
- [RoboCasa365: A Large-Scale Simulation Framework for Training and Benchmarking Generalist Robots](https://openreview.net/forum?id=tQJYKwc3n4)
- [RoboCurate: Harnessing Diversity with Action-Verified Synthetic Data for Robot Learning](https://arxiv.org/abs/2602.18742)
- [RoboReward: General-Purpose Vision-Language Reward Models for Robotics](https://arxiv.org/abs/2601.00675)
- [Robot Control Stack: A Lean Ecosystem for Robot Learning at Scale](https://arxiv.org/abs/2509.14932)
- [Robot World Models Are Not Invariant to How the Actions Are Written](https://arxiv.org/abs/2609.23252)
- [Robota-Embed: Unified VLA Embeddings for Robot In-Context Learning and Evolution](https://arxiv.org/abs/2610.19495)
- [RoboTok: A Scalable Data Engine for Internet Demonstration Video Retrieval and Dexterous Manipulation Learning](https://arxiv.org/abs/2609.03199)
- [Robust In-Hand Manipulation via Priors in Reinforcement Learning and Mechanical Design](https://arxiv.org/abs/2607.12105)
- [roto 2.0: The Robot Tactile Olympiad](https://arxiv.org/abs/2605.21429)
- [SageVLA-D0: A Dual-System Framework for High-Frequency Interaction-Aware Dexterous Manipulation](https://arxiv.org/abs/2612.02556)
- [SemanticFeels: Semantic Labeling during In-Hand Manipulation](https://arxiv.org/abs/2602.14099)
- [SERNF: Sample-Efficient Real-World Dexterous Policy Fine-Tuning via Action-Chunked Critics and Normalizing Flows](https://arxiv.org/abs/2602.09580)
- [SimToolReal: An Object-Centric Policy for Zero-Shot Dexterous Tool Manipulation](https://arxiv.org/abs/2602.16863)
- [Solving a Giant Rubik's Cube with a Quadruped Robot](https://arxiv.org/abs/2610.24610)
- [SPIDER: Scalable Physics-Informed Dexterous Retargeting](https://arxiv.org/abs/2511.09484)
- [SpikePingpong: Spike Vision-based Fast-Slow Pingpong Robot System](https://arxiv.org/abs/2506.06690)
- [StarVLA: A Lego-like Codebase for Vision-Language-Action Model Developing](https://arxiv.org/abs/2604.05014)
- [StressDream: Steering Video World Models for Robust Policy Evaluation and Improvement](https://arxiv.org/abs/2606.00267)
- [T-800: An 800 Hz Data Glove for Precise Hand Gesture Tracking](https://arxiv.org/abs/2603.26403)
- [T-Rex: Tactile-Reactive Dexterous Manipulation](https://arxiv.org/abs/2606.17055)
- [TaCauchy: An Extensible FEM Framework for Vision-Based Tactile Simulation](https://arxiv.org/abs/2606.20426)
- [TacBPM: A Tactile-conditioned Behavior Prior Model for Dexterous Reorientation](https://arxiv.org/abs/2609.18174)
- [Tacmap: Bridging the Tactile Sim-to-Real Gap via Geometry-Consistent Penetration Depth Map](https://arxiv.org/abs/2602.21625)
- [Tactile Genesis: Exploring Tactile Sensors at Scale for Learning Dexterous Tasks](https://arxiv.org/abs/2606.22332)
- [Tactile Modality Fusion for Vision-Language-Action Models](https://arxiv.org/abs/2603.14604)
- [TactileLab: Efficient Shear-Sensitive Tactile Simulation for Dexterous Sim2Real Robotic Manipulation](https://shanluo.github.io/ViTacWorkshops/assets/accepted_paper/pdf/18.pdf)
- [They See Me Rolling: High-Speed Event Vision-Based Tactile Roller Sensor for Large Surface Inspection](https://arxiv.org/abs/2507.19914)
- [ThinkWorld: World Imagination Reinforces Chain-of-Dynamics Reasoning](https://arxiv.org/abs/2610.37666)
- [Towards Human-level Dexterous Teleoperation](https://arxiv.org/abs/2607.11481)
- [Towards Human-Like Manipulation through RL-Augmented Teleoperation and Mixture-of-Dexterous-Experts VLA](https://arxiv.org/abs/2603.08122)
- [Training Tactile Sensors to Learn Force Sensing from Each Other](https://arxiv.org/abs/2503.01058)
- [UniDex: A Robot Foundation Suite for Universal Dexterous Hand Control from Egocentric Human Videos](https://arxiv.org/abs/2603.22264)
- [UniVTAC: A Unified Simulation Platform for Visuo-Tactile Manipulation Data Generation, Learning, and Benchmarking](https://arxiv.org/abs/2602.10093)
- [ViserDex: Visual Sim-to-Real for Robust Dexterous In-hand Reorientation](https://arxiv.org/abs/2604.11138)
- [Vision-Language-Action or World-Action? Just Action Models](https://arxiv.org/abs/2610.37219)
- [Visuo-Tactile World Models](https://arxiv.org/abs/2602.06001)
- [ViTac-Tracing: Visual-Tactile Imitation Learning of Deformable Object Tracing](https://arxiv.org/abs/2603.18784)
- [ViTacGen: Robotic Pushing with Vision-to-Touch Generation](https://arxiv.org/abs/2510.14117)
- [WAMology: What Matters in World Action Modeling](https://arxiv.org/abs/2612.29375)
- [Web2Grasp: Learning Functional Grasps from Web Images of Hand-Object Interactions](https://arxiv.org/abs/2505.05517)
- [What Matters for Simulation to Online Reinforcement Learning on Real Robots](https://arxiv.org/abs/2602.20220)
- [When Life Gives You BC, Make Q-functions: Extracting Q-values from Behavior Cloning for On-Robot Reinforcement Learning](https://arxiv.org/abs/2605.05172)
- [Which Taxels, Not How Many: Tactile Sensor Placement for Dexterous Policies](https://arxiv.org/abs/2611.10647)
- [Whole-Body Dexterity](https://arxiv.org/abs/2610.22184)
- [WM-Craftnet: World Synesthesia Model for Generalizable and Robust Dexterous In-Hand Manipulation](https://arxiv.org/abs/2609.07002)
- [Zero-WAM: In-Context World-Action Modeling from Human Videos for Open-Ended Task Generalization](https://arxiv.org/abs/2608.26103)
- [ZeroDex: Zero-Shot Long-Horizon Dexterous Manipulation via Multi-View 3D-Grounded VLM Reasoning](https://arxiv.org/abs/2606.19340)

"""

# 2. Ask the user for the title of the picture
# picture_title = input("Please provide the title for the picture (without the .png extension): ")
picture_title = "2026"

# 3. Extract the words from the titles (excluding the links)
titles = re.findall(r"\[(.*?)\]\(.*?\)", papers_input)

keywords = []
for title in titles:
    for word in title.split():
        cleaned_word = re.sub(r'[^a-zA-Z]', '', word).lower()  # Removing non-alphabetic characters and converting to lowercase
        if cleaned_word not in stopwords:
            keywords.append(synonyms.get(cleaned_word, cleaned_word))

# Counting keyword frequencies
keyword_freq = Counter(keywords)

# Color words by frequency: the more frequent, the darker the green
max_freq = max(keyword_freq.values())

def freq_color(word, **kwargs):
    shade = 0.4 + 0.6 * (keyword_freq[word] / max_freq) ** 0.5  # skip the near-white end of the colormap
    r, g, b, _ = plt.get_cmap("Greens")(shade, bytes=True)
    return f"rgb({r}, {g}, {b})"

# 4. Create the word cloud with landscape ratio and save it
wordcloud = WordCloud(width=2000,
                      height=500,
                      color_func=freq_color,
                      random_state=42, # same layout on every run
                      background_color="rgba(255, 255, 255, 0)",
                      mode="RGBA").generate_from_frequencies(keyword_freq)
plt.figure(figsize=(20,5))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.tight_layout()

# Save the image in the same location as the code
file_name = f"{picture_title}.png"
plt.savefig(file_name, bbox_inches="tight", pad_inches=0, transparent=True)
print(f"Word cloud saved as {file_name}")