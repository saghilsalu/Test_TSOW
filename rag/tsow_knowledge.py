# tsow_knowledge.py

TSOW_FIELD_KNOWLEDGE = [

    {
        "standard_field": "Company Name",
        "output_path": "company_name",
        "description": (
            "The official name of the company, organization, "
            "ISV, or business participating in the engagement."
        ),
        "alternate_names": [
            "Company", "Organization", "Organization Name",
            "ISV Name", "Partner Name", "Business Name"
        ],
        "matching_guidance": (
            "Identify the organization participating in the engagement. "
            "Distinguish the company from its product, platform, "
            "customers, and technology partners. Search the entire "
            "questionnaire because the company name may appear in "
            "any answer."
        ),
        "answer_format": (
            "Preserve the official organization name. Include a "
            "commonly stated abbreviation when useful."
        )
    },

    {
        "standard_field": "Product Name",
        "output_path": "product_name",
        "description": (
            "The name of the product, software, platform, application, "
            "service, or solution being developed, evaluated, or optimized."
        ),
        "alternate_names": [
            "Product", "Solution Name", "Application Name",
            "Platform Name", "Software Product", "Product / Solution"
        ],
        "matching_guidance": (
            "Identify the actual product or solution. Do not confuse "
            "the product with the company, an individual AI model, "
            "a framework, or a hardware platform. Search all answers "
            "for product references."
        ),
        "answer_format": (
            "Product or solution name, preserving its stated full name "
            "and abbreviation where available."
        )
    },

    {
        "standard_field": "BU",
        "output_path": "bu",
        "description": (
            "The business unit, organizational division, or formal "
            "business group associated with the engagement."
        ),
        "alternate_names": [
            "Business Unit", "Division", "Business Division",
            "Organization Unit", "BU"
        ],
        "matching_guidance": (
            "Extract only an explicitly identified organizational "
            "business unit or division. Do not infer a BU from a "
            "product category, customer industry, cloud provider, "
            "hardware platform, or technical workload."
        ),
        "answer_format": "Business unit or division name."
    },

    {
        "standard_field": "Key Contacts",
        "output_path": "key_contacts",
        "description": (
            "People involved in the engagement, including their names, "
            "roles, responsibilities, and organizational affiliations."
        ),
        "alternate_names": [
            "Contacts", "Key Stakeholders", "Project Contacts",
            "Stakeholders", "Engagement Team"
        ],
        "matching_guidance": (
            "Identify explicitly named people and their roles. Preserve "
            "the distinction between Intel, ISV, and CRM contacts. "
            "Do not infer a person's identity from an email domain, "
            "company name, or job function."
        ),
        "answer_format": (
            "Place supported contact information in the appropriate "
            "Intel, ISV, or CRM subfield. Use null when unavailable."
        )
    },

    {
        "standard_field": "Value Proposition",
        "output_path": "value_proposition",
        "description": (
            "A concise, customer-centric explanation of how the AI solution directly "
            "benefits the end-user, the problems it resolves, and the concrete value it delivers."
        ),
        "alternate_names": [
            "Business Value", "Solution Benefits", "Customer Value",
            "Value Statement", "Business Impact", "Customer Benefits"
        ],
        "matching_guidance": (
            "Identify and extract the direct business and technical benefits the solution provides "
            "specifically to its customers or end-users. Focus heavily on real-world outcomes "
            "(such as cost reduction, personalized decision-making, latency improvements, or enhanced "
            "user support). "
            "Strictly EXCLUDE financial company stats (e.g., funding, revenue), internal development "
            "roadmaps, and generic company background narratives. Synthesize the findings into a "
            "highly concise customer benefit statement."
        ),
        "answer_format": (
            "Provide a readable, highly focused summary of exactly three sentences. The first sentence "
            "must define the core problem addressed; the second sentence must explain how the solution "
            "directly benefits the customer; and the third sentence must state the expected technical "
            "or business impact of the optimization. Do not write more than three sentences."
        )
    },

    {
        "standard_field": "Targeted AI Approach",
        "output_path": "targeted_ai_approach",
        "description": (
            "The overall AI methodology, architecture, models, "
            "workloads, software technologies, optimization methods, "
            "operating system, and target hardware used or planned "
            "for the solution."
        ),
        "alternate_names": [
            "AI Approach", "AI Strategy", "AI Architecture",
            "AI Methodology", "Target AI Architecture"
        ],
        "matching_guidance": (
            "This is a parent section. Populate its existing child "
            "fields rather than creating a separate value. Classify "
            "each technical detail according to the definitions of "
            "the child fields. A single questionnaire answer may "
            "provide information for multiple child fields."
        ),
        "answer_format": (
            "Populate the existing nested fields individually."
        )
    },

    {
        "standard_field": "Use Case",
        "output_path": "targeted_ai_approach.use_case",
        "description": (
            "The core, high-level functional applications, tasks, or processing capabilities "
            "that the AI system directly performs to solve a business or technical problem."
        ),
        "alternate_names": [
            "Application", "AI Use Case", "Usage Scenario", "Target Application", 
            "Core Capabilities", "Functional Scenario"
        ],
        "matching_guidance": (
            "Identify and extract only the primary functional use cases or capability names "
            "(e.g., specific processing tasks, real-time actions, or decision-support scenarios). "
            "Strictly EXCLUDE company background descriptions, long-term business roadmaps "
            "(e.g., 'scale the flywheel over the next 2-3 years'), broad organizational missions, "
            "and details about infrastructure optimization. Keep each identified use case to a short, "
            "action-oriented phrase."
        ),
        "answer_format": (
            "Provide a flat, comma-separated list of only the identified core use cases or functional "
            "capabilities (e.g., Capability 1, Processing Task 2). Strictly exclude introductory "
            "descriptions, company names, background narratives, and complete sentences."
        )
    },

    {
        "standard_field": "AI Workload Category",
        "output_path": "targeted_ai_approach.ai_workload",
        "description": (
            "The high-level domain or categorical type of the AI model being optimized "
            "(e.g., LLM, CV, VLM, GNN, RecSys, Audio)."
        ),
        "alternate_names": [
            "AI Workload", "Model Type", "Model Domain", "AI Workload Category",
            "Target AI Domain", "Model Classification"
        ],
        "matching_guidance": (
            "Identify the primary type or domain of the model being optimized from the text "
            "and map it strictly to its standard industry acronym. Refer to the mapping rules below:\n\n"
            "1. MAPPING RULES:\n"
            "   - If it is a Large Language Model or text generation model (e.g., Llama, GPT, BioBERT, BERT), "
            "map and extract: LLM\n"
            "   - If it is a Computer Vision model (e.g., YOLO, ResNet, CNN, segmentation, object detection), "
            "map and extract: CV\n"
            "   - If it is a Vision-Language Model (e.g., CLIP, Llava), map and extract: VLM\n"
            "   - If it is a Graph Neural Network (e.g., GNN, TGN, GCN), map and extract: GNN\n"
            "   - If it is a Recommendation System, map and extract: RecSys\n\n"
            "2. EXCLUSIONS: Strictly EXCLUDE individual model names (e.g., do not output 'BioBERT' or 'YOLOv8'), "
            "software frameworks, libraries, training/inference parameters, and descriptive context."
        ),
        "answer_format": (
            "Provide a flat, comma-separated list of only the high-level model domain acronyms "
            "(e.g., LLM, GNN). Do not include model names, descriptions, or sentences."
        )
    },

    
    
    {
        "standard_field": "Intel Software Stack",
        "output_path": "targeted_ai_approach.intel_software_stack",
        "description": (
            "Specific software tools, runtimes, or SDKs developed by Intel that are "
            "explicitly named or conditionally implied by the hardware deployment environment."
        ),
        "alternate_names": [
            "Intel Software Stack", "Intel Software", "Intel Runtimes",
            "Target Inference Engines", "Intel Software Frameworks"
        ],
        "matching_guidance": (
            "Analyze the source text (questionnaire or transcript) and extract the Intel software "
            "products using the following strict priority rules:\n\n"
            "1. EXPLICIT EVIDENCE (Highest Priority): If specific Intel software products are "
            "explicitly mentioned by name (e.g., IPEX, Intel MKL, Intel Neural Compressor, "
            "OpenVINO, etc.), extract only those named products.\n\n"
            "2. CONDITIONAL FALLBACK (Use only if no specific software is named): If no Intel "
            "software is explicitly named, but the text mentions target hardware systems, apply "
            "the following defaults:\n"
            "   - If 'AI PC', 'local PC', 'client CPU', or 'local edge device' is mentioned, "
            "default to and extract 'OpenVINO'.\n"
            "   - If dedicated accelerators GPUs or discrete hardware accelerators along with Xeon machine are "
            "mentioned, default to and extract 'LLM Scaler'.\n\n"
            "3. EXCLUSIONS: Strictly exclude general hardware details, non-Intel software, and "
            "any background descriptions."
        ),
        "answer_format": (
            "Provide a flat, comma-separated list of only the identified or defaulted Intel "
            "software product names (e.g., OpenVINO, LLM Scaler). Do not write sentences, include "
            "punctuation other than commas, or describe the hardware."
        )
    },

    {
        "standard_field": "Models",
        "output_path": "models",
        "description": (
            "The primary AI, ML, or deep learning model architecture used in the solution, "
            "prefixed with 'Custom' if auxiliary models or bespoke layers are integrated."
        ),
        "alternate_names": [
            "Model Name", "Primary Model", "AI Models", "Core Model",
            "Base Model", "Neural Networks"
        ],
        "matching_guidance": (
            "Identify and extract the single primary model or core base model being used in the solution "
            "(e.g., 'BioBERT', 'Llama 3'). \n\n"
            "Apply the following conditional formatting rules:\n"
            "1. PRIMARY MODEL ONLY: If only one primary model is mentioned without any custom wrappers "
            "or secondary models, extract just its clean, short name (e.g., 'BioBERT').\n"
            "2. CONDITIONAL CUSTOM PREFIX: If auxiliary helper models are mentioned alongside the main model, "
            "or if the text explicitly states a custom implementation/architecture built above, below, or "
            "around the primary model, prepend 'Custom' to the front of the model's name (e.g., 'Custom BioBERT').\n"
            "3. PURE CUSTOM: If the solution uses an entirely bespoke, scratch-built model rather than "
            "a known pre-trained model base, output 'Custom'.\n\n"
            "Strictly EXCLUDE secondary model names, fine-tuning adapters (like LoRA), parameter counts, "
            "architectural details, and system explanations."
        ),
        "answer_format": (
            "Provide only the primary model name, optionally prefixed with 'Custom' (e.g., 'ModelName' "
            "or 'Custom ModelName' or 'Custom'). Do not provide a list of multiple distinct models, "
            "descriptions, or punctuation."
        )
    },

    {
        "standard_field": "Model Optimizations",
        "output_path": "targeted_ai_approach.model_optimizations",
        "description": (
            "Specific precision formats, numerical representations, or mathematical model "
            "compression techniques applied to weights or activations to optimize inference."
        ),
        "alternate_names": [
            "Model Optimization", "Optimization Precision", 
            "Quantization Formats", "Precision Formats", "Model Compression"
        ],
        "matching_guidance": (
            "Identify and extract the numerical precision formats (quantization types) using the "
            "following strict priority rules:\n\n"
            "1. EXPLICIT EVIDENCE (Highest Priority): If specific precision formats (e.g., INT8, FP16, "
            "BF16, FP32) are explicitly mentioned in the source questionnaire or transcript, extract "
            "only those specified formats.\n\n"
            "2. CONDITIONAL FALLBACK (Use only if no formats are explicitly mentioned): Analyze the "
            "types of models or hardware discussed in the text and apply these default values:\n"
            "   - If Computer Vision (CV) models are used (e.g., YOLO, ResNet, segmentation, object detection), "
            "default to: INT4, INT8, FP16, FP32.\n"
            "   - If Very Large Models (e.g., GPT-scale, large parameter LLMs) or Intel Xeon (XEON) systems "
            "are used, default to: INT4, INT8.\n"
            "   - If standard Large Language Models (LLMs) are used, default to: INT8, FP16, FP32.\n\n"
            "Strictly EXCLUDE execution engines (e.g., OpenVINO), hardware architectures, and "
            "parameter-efficient fine-tuning methods (e.g., LoRA)."
        ),
        "answer_format": (
            "Provide a flat, comma-separated list of only the identified or defaulted precision formats "
            "(e.g., INT8, FP16, FP32). Do not write sentences, include bullet points, or output "
            "descriptive statuses."
        )
    },

    {
        "standard_field": "OS",
        "output_path": "targeted_ai_approach.os",
        "description": (
            "Operating systems and versions used or planned for "
            "development, training, testing, or deployment."
        ),
        "alternate_names": [
            "Operating System", "Platform OS",
            "Deployment OS", "System Software"
        ],
        "matching_guidance": (
            "Extract operating system names, distributions, versions, "
            "and deployment options. Distinguish current environments "
            "from optional or planned environments. Do not confuse "
            "an operating system with a programming language or "
            "software framework."
        ),
        "answer_format": (
            "Preserve operating system names, versions, and stated "
            "deployment context."
        )
    },

    
{
    "standard_field": "Intel Target Hardware",
    "output_path": "targeted_ai_approach.intel_target_hardware",

    "description": (
        "Intel hardware platforms, processors, architectures, "
        "accelerators, and processor-level hardware capabilities "
        "explicitly used or targeted for development, training, "
        "inference, optimization, testing, or deployment."
    ),

    "alternate_names": [
        "Target Hardware", "Hardware Platform", "Target Platform",
        "Processor", "CPU", "GPU", "Intel Architecture",
        "Deployment Hardware", "Target Processor"
    ],

    "matching_guidance": (
        "Search the entire questionnaire for Intel hardware "
        "references, regardless of the question heading. "

        "INCLUDE ONLY Intel hardware-related technologies, such as "
        "Intel processor families, processor architectures, "
        "specific CPU models, GPUs, accelerators, and processor-level "
        "hardware capabilities or instruction extensions. "

        "Examples include Intel Xeon, Intel Core, Intel Arc, "
        "Intel Data Center GPU, Intel Gaudi, Intel AMX, and "
        "other explicitly identified Intel hardware platforms "
        "or processor capabilities. "

        "STRICT EXCLUSION RULES: "
        "Do not include software libraries, SDKs, runtimes, "
        "optimization frameworks, development tools, programming "
        "frameworks, or operating systems. "

        "Examples of technologies that must NOT be included include "
        "OpenVINO, Intel Extension for PyTorch (IPEX), Intel oneAPI, "
        "Intel MKL, Intel VTune, PyTorch, TensorFlow, Ubuntu, "
        "Windows, and other operating systems or software tools. "

        "Do not classify a software product as hardware merely "
        "because it is developed by Intel or optimized for Intel "
        "processors. "

        "Distinguish Intel hardware from third-party cloud "
        "instances and non-Intel hardware. Cloud instance types "
        "such as AWS p4d, p5, c6i, and c7i must not be included "
        "unless an Intel hardware model is explicitly identified. "

        "Do not infer an Intel processor SKU from an architecture "
        "family. Preserve the distinction between explicitly "
        "mentioned hardware and proposed or target hardware. "

        "If no Intel hardware or processor-level hardware "
        "capability is explicitly identified, return an empty "
        "value."
    ),

    "answer_format": (
        "Return only explicitly identified Intel hardware platforms, "
        "processor architectures, models, accelerators, and "
        "processor-level hardware capabilities. Include their "
        "current or target status and stated purpose where available. "
        "Use a semicolon-separated list. "
        "Exclude software and operating systems. "
        "If no qualifying hardware is mentioned, return an empty string."
    )
},


    {
    "standard_field": "Performance Metrics",
    "output_path": "performance_metrics",
    "description": (
        "The names of the quantitative criteria, key performance indicators (KPIs), "
        "or dimensions used to evaluate system speed, efficiency, quality, or capacity."
    ),
    "alternate_names": [
        "Performance Criteria", "KPI Names", "Evaluation Metrics",
        "System KPI Dimensions", "Performance Indicators", "Benchmark Metrics"
    ],
    "matching_guidance": (
        "Identify and extract only the names or categories of the performance metrics mentioned "
        "(such as latency, throughput, accuracy, error rate, memory utilization, or concurrency). "
        "Do NOT extract the actual numerical values, targets, units, thresholds, or "
        "test conditions associated with those metrics. "
        "If a specific metric variant is mentioned (e.g., 'p95 latency' or 'F1 score'), extract the "
        "name of that metric directly as stated. Do not include extra descriptive words."
    ),
    "answer_format": (
        "Output the identified metric names line-by-line, with exactly one metric name per line. "
        "CRITICAL: Do NOT use commas (','), semicolons (';'), or periods ('.') to separate or end the lines. "
        "Strictly follow this vertical format:\n\n"
        "CORRECT:\n"
        "Metric-1\n"
        "Metric-2\n"
        "Metric-3\n\n"
        "INCORRECT:\n"
        "Metric-1; Metric-2; Metric-3;"
    )
}
,

    {
        "standard_field": "Success Criteria",
        "output_path": "success_criteria",
        "description": (
            "The business, technical, operational, and measurable "
            "outcomes that define whether the engagement or solution "
            "has achieved its intended objectives."
        ),
        "alternate_names": [
            "Success Metrics", "Acceptance Criteria",
            "Expected Outcomes", "Project Goals",
            "Business Objectives"
        ],
        "matching_guidance": (
            "Search the entire questionnaire for explicit objectives "
            "and conditions for success, including optimization goals, "
            "cost reduction, latency improvement, throughput, privacy, "
            "scalability, deployment outcomes, and acceptance conditions. "
            "These may appear in product descriptions or roadmap answers "
            "rather than a section named success criteria. Preserve "
            "numerical targets when explicitly stated. Distinguish "
            "objectives from achieved results and do not turn a general "
            "aspiration into a measurable commitment."
        ),
        "answer_format": (
            "Include all supported success objectives and acceptance "
            "conditions, preserving their scope and measurable targets."
        )
    },

    {
        "standard_field": "Optimization Lead & System Availability",
        "output_path": "dependencies",
        "description": (
            "A single, natural-language sentence detailing the optimization ownership "
            "and the dynamic availability of the host hardware system."
        ),
        "alternate_names": [
            "Dependencies", "Optimization Lead", "Project Ownership", "System Availability",
            "Delivery Model", "Deployment Prerequisites"
        ],
        "matching_guidance": (
            "Analyze the source text to determine the optimization ownership and system availability. "
            "Apply these extraction, mapping, and phrasing rules:\n\n"
            "1. OPTIMIZATION LEAD (Identify the category):\n"
            "   - 'TSE led optimization' if Intel or TSE engineers are executing the optimizations.\n"
            "   - 'Self optimization' if the client or ISV is implementing optimizations independently by themselves.\n"
            "   - 'Co-development' if it is a joint or collaborative effort between intel and the client.\n\n"
            "2. HARDWARE SYSTEM REWRITE:\n"
            "   - Identify the physical host hardware (such as 'Xeon 6 Granite Rapids', 'Zion', 'AI PCs', etc.).\n"
            "   - Dynamically rephrase this hardware into the format: 'Availability of [Short Hardware Name] systems'. "
            "For example, 'Xeon 6 Granite Rapids 6737P' must be rewritten as 'Availability of Xeon systems'.\n\n"
            "3. EXCLUSIONS: Strictly EXCLUDE software libraries (MKL, OpenVINO) and operating systems (Ubuntu)."
        ),
        "answer_format": (
            "Combine the two extracted values into a single, cohesive sentence using the structure: "
            "'[Optimization Lead] is planned along with the [Hardware Rewrite].' "
            "Do NOT use semicolons, and do NOT output raw model numbers or software libraries. "
            "Use this exact structure:\n\n"
            "CORRECT:\n"
            "Self optimization is planned along with the Availability of Xeon systems.\n\n"
            "INCORRECT:\n"
            "Self optimization; Xeon 6 Granite Rapids 6737P"
        )
    }





]
