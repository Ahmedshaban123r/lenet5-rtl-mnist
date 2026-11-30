// ============================================================
// fc_par.v — Fully-Connected Layer (25 Parallel MACs)
// ============================================================
// Parameterized for any input/output size:
//   FC1: IN_FEAT=400, OUT_FEAT=120, HAS_RELU=1
//   FC2: IN_FEAT=120, OUT_FEAT=84,  HAS_RELU=1
//   FC3: IN_FEAT=84,  OUT_FEAT=10,  HAS_RELU=0
//
// Architecture:
//   Phase 1 — LOAD: copy input vector into local registers (IN_FEAT cycles)
//   Phase 2 — MAC:  25 parallel MACs per neuron, iterate ceil(IN_FEAT/25) groups
//             On last group: bias + round + ReLU + store (merged, no WRITE state)
//
// Latency per instance:
//   FC1: 400 + 120×16 = 2,320 cycles
//   FC2: 120 + 84×5   = 540 cycles
//   FC3: 84  + 10×4   = 124 cycles
//
// Resources: 25 multipliers, 24 adders per instance
// ============================================================

module fc_par #(
    parameter IN_FEAT     = 400,
    parameter OUT_FEAT    = 120,
    parameter HAS_RELU    = 1,
    parameter N_MACS      = 25,
    parameter W_HEX_FILE  = "fc1_weights.hex",
    parameter B_HEX_FILE  = "fc1_bias.hex"
)(
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    output reg         done,

    // Input read port
    output reg  [12:0] in_addr,
    input  wire [15:0] in_data,

    // Output read port
    input  wire [12:0] out_addr,
    output wire [15:0] out_data
);

    localparam FRAC      = 9;
    localparam W_SIZE    = OUT_FEAT * IN_FEAT;
    // Number of MAC groups per neuron: ceil(IN_FEAT / N_MACS)
    localparam N_GROUPS  = (IN_FEAT + N_MACS - 1) / N_MACS;
    // How many MACs are active in the last (possibly partial) group
    localparam LAST_CNT  = IN_FEAT - (N_GROUPS - 1) * N_MACS;

    // ────────────────────────────────────────
    // FSM
    // ────────────────────────────────────────
    localparam S_IDLE = 2'd0;
    localparam S_LOAD = 2'd1;
    localparam S_MAC  = 2'd2;

    reg [1:0] state;

    // ────────────────────────────────────────
    // Memory
    // ────────────────────────────────────────
    reg signed [15:0] in_buf [0:IN_FEAT-1];     // local copy of input vector
    reg signed [15:0] w_mem  [0:W_SIZE-1];      // weights
    reg signed [15:0] b_mem  [0:OUT_FEAT-1];    // biases
    reg signed [15:0] out_mem[0:OUT_FEAT-1];    // output neurons

    initial begin
        $readmemh(W_HEX_FILE, w_mem);
        $readmemh(B_HEX_FILE, b_mem);
    end

    assign out_data = out_mem[out_addr];

    // ────────────────────────────────────────
    // Counters
    // ────────────────────────────────────────
    reg [12:0] load_cnt;
    reg [6:0]  neuron;     // current output neuron
    reg [4:0]  group;      // current MAC group within neuron (0..N_GROUPS-1)

    // ────────────────────────────────────────
    // Accumulator
    // ────────────────────────────────────────
    reg signed [31:0] acc;

    // ────────────────────────────────────────
    // 25 parallel multipliers
    // ────────────────────────────────────────
    // Base index into input/weight for current group
    wire [12:0] base_idx = group * N_MACS;

    // How many MACs are valid in this group
    wire [4:0] active_count = (group == N_GROUPS - 1) ? LAST_CNT[4:0] : N_MACS[4:0];

    wire signed [31:0] tap_prod [0:N_MACS-1];

    genvar gi;
    generate
        for (gi = 0; gi < N_MACS; gi = gi + 1) begin : MAC
            wire [12:0] feat_idx = base_idx + gi;
            wire signed [15:0] ival = (feat_idx < IN_FEAT) ? in_buf[feat_idx] : 16'sd0;
            wire [16:0] w_addr = neuron * IN_FEAT + feat_idx;
            wire signed [15:0] wval = (feat_idx < IN_FEAT) ? w_mem[w_addr] : 16'sd0;
            assign tap_prod[gi] = ival * wval;
        end
    endgenerate

    // --- Adder tree: 25 → 1 ---
    // (Same 5-level structure as conv modules)
    wire signed [31:0] tree_l1 [0:12];
    generate
        for (gi = 0; gi < 12; gi = gi + 1) begin : L1
            assign tree_l1[gi] = tap_prod[gi*2] + tap_prod[gi*2 + 1];
        end
    endgenerate
    assign tree_l1[12] = tap_prod[24];

    wire signed [31:0] tree_l2 [0:6];
    generate
        for (gi = 0; gi < 6; gi = gi + 1) begin : L2
            assign tree_l2[gi] = tree_l1[gi*2] + tree_l1[gi*2 + 1];
        end
    endgenerate
    assign tree_l2[6] = tree_l1[12];

    wire signed [31:0] tree_l3 [0:3];
    generate
        for (gi = 0; gi < 3; gi = gi + 1) begin : L3
            assign tree_l3[gi] = tree_l2[gi*2] + tree_l2[gi*2 + 1];
        end
    endgenerate
    assign tree_l3[3] = tree_l2[6];

    wire signed [31:0] tree_l4 [0:1];
    assign tree_l4[0] = tree_l3[0] + tree_l3[1];
    assign tree_l4[1] = tree_l3[2] + tree_l3[3];

    wire signed [31:0] mac_sum;
    assign mac_sum = tree_l4[0] + tree_l4[1];

    // ────────────────────────────────────────
    // Bias + Round + Saturate + ReLU
    // ────────────────────────────────────────
    wire signed [31:0] acc_final     = acc + mac_sum;
    wire signed [31:0] acc_plus_bias = acc_final + ({{16{b_mem[neuron][15]}}, b_mem[neuron]} <<< FRAC);
    wire signed [31:0] acc_rounded   = (acc_plus_bias + 32'sd256) >>> FRAC;

    wire overflow_pos = (~acc_rounded[31]) && (|acc_rounded[30:15]);
    wire overflow_neg =  (acc_rounded[31]) && (~&acc_rounded[30:15]);
    wire signed [15:0] acc_q79 = overflow_pos ? 16'sh7FFF :
                                 overflow_neg ? 16'sh8000 :
                                 acc_rounded[15:0];

    wire signed [15:0] acc_out = (HAS_RELU && acc_q79[15]) ? 16'sd0 : acc_q79;

    // ────────────────────────────────────────
    // FSM
    // ────────────────────────────────────────
    always @(posedge clk) begin
        if (rst) begin
            state    <= S_IDLE;
            done     <= 1'b0;
            load_cnt <= 0;
            neuron   <= 0;
            group    <= 0;
            acc      <= 0;
            in_addr  <= 0;
        end
        else begin
            case (state)

                S_IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        load_cnt <= 0;
                        in_addr  <= 0;
                        state    <= S_LOAD;
                    end
                end

                // ── LOAD: copy input vector into local buffer ──
                S_LOAD: begin
                    if (load_cnt > 0) begin
                        in_buf[load_cnt - 1] <= $signed(in_data);
                    end

                    if (load_cnt == IN_FEAT) begin
                        neuron <= 0;
                        group  <= 0;
                        acc    <= 0;
                        state  <= S_MAC;
                    end
                    else begin
                        in_addr  <= load_cnt;
                        load_cnt <= load_cnt + 1;
                    end
                end

                // ── MAC: N_GROUPS cycles per neuron ──
                S_MAC: begin
                    if (group == N_GROUPS - 1) begin
                        // Last group — write result (FSM optimization)
                        out_mem[neuron] <= acc_out;

                        if (neuron == OUT_FEAT - 1) begin
                            done  <= 1'b1;
                            state <= S_IDLE;
                        end
                        else begin
                            neuron <= neuron + 1;
                            group  <= 0;
                            acc    <= 0;
                        end
                    end
                    else begin
                        // Intermediate group — accumulate
                        acc   <= acc + mac_sum;
                        group <= group + 1;
                    end
                end

            endcase
        end
    end

endmodule