class Config:
    def __init__(self):
        # antenna / channel
        self.bs_antenna_num = 64
        self.bs_antenna_spacing = 0.5
        self.ue_antenna_num = 1
        self.ofdm_selected_subcarriers = [0]

        # paths
        self.folder_name = "/home/ruihang/dataset/DeepMIMO/"
        self.output_folder = "/home/ruihang/dataset/DeepMIMO/output/"

        # dataset / probing
        self.scenario = "boston5g_28"
        self.channel_threshold = 1e-8
        self.DFT_codebook_size = 64
        self.DFT_select_codebook_size = 32
        self.target_snr = None
        self.bs_total_power = 1.0
        self.num_groups = 10240
        self.users_per_group = 1

        # train split / loader
        self.train_ratio = 0.8
        self.val_ratio = 0.1
        self.batch_size = 64
        self.num_workers = 4
        self.pin_memory = True

        # model selection
        self.model_name = "unet"

        # model / unet
        self.base_channels = 64
        self.channel_mults = [1, 2, 4, 8]
        self.time_dim = 256
        self.context_dim = 256
        self.n_prompt_tokens = 8
        self.attn_depth = 2
        self.heads = 8
        self.dim_head = 32
        self.dropout = 0.0
        self.res_blocks_per_level = 2
        self.attn_levels = "all"
        self.context_layernorm = True
        self.use_attn_in_up = True

        # model / DiT
        self.dit_hidden_size = 256
        self.dit_depth = 8
        self.dit_heads = 8
        self.dit_dim_head = 32
        self.dit_mlp_ratio = 4.0
        self.dit_dropout = 0.0
        self.dit_max_seq_len = 256
        self.dit_use_conv_stem = True
        self.dit_prompt_attn_depth = 2

        # diffusion
        self.timesteps = 1000
        self.beta_start = 1e-4
        self.beta_end = 2e-2

        # optimization
        self.epochs = 600
        self.lr = 1e-4
        self.weight_decay = 1e-4
        self.grad_clip = 1.0
        self.amp = True
        self.save_every = 50
        self.resume = None

        # auxiliary SINR-aligned training loss
        self.sinr_loss_weight = 0.01
        self.sinr_objective = "min_sinr"   # "sum_rate" or "min_sinr"
        self.sinr_softmin_tau = 0.2

        # runtime / distributed
        self.seed = 42
        self.debug = False
        self.dist_url = "env://"
        self.print_model_summary = False
        self.show_tqdm = True

        # optional log path override
        self.log_file_path = None

        # dataset cache
        self.enable_dataset_cache = True
        self.dataset_cache_root = "/home/ruihang/dataset/DeepMIMO/dataset_cache/"
        self.dataset_build_workers = 4
