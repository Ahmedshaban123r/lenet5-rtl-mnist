// ============================================================
// conv1_par.v — Conv1 Parallel MAC Engine (25 MACs)
// ============================================================
// Input:   28×28×1  image         (Q7.9, 16-bit signed)
// Output:  28×28×6  feature map   (Q7.9, after ReLU)
// Kernel:  5×5, padding=2, stride=1, 6 output channels
//
// Architecture: 25 parallel multipliers + 5-level adder tree.
//   All 25 kernel products computed in 1 cycle.
//   Bias + round + ReLU + store merged into MAC cycle (no WRITE state).
//
// Latency: 4,704 cycles (6 filters × 28 × 28 = 4,704 pixels, 1 cyc each)
//          + 1 cycle startup = 4,705 total
//
// Resources: 25 multipliers (16×16), 24 adders (32-bit), ~5 KB reg
// ============================================================

module conv1_par (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    output reg         done,

    // Output read port (downstream layer reads results)
    input  wire [12:0] out_addr,   // 0..4703 (6×28×28 - 1)
    output wire [15:0] out_data    // Q7.9
);

    // ────────────────────────────────────────
    // Parameters
    // ────────────────────────────────────────
    localparam IMG_H     = 28;
    localparam IMG_W     = 28;
    localparam K         = 5;
    localparam PAD       = 2;
    localparam N_FILTERS = 6;
    localparam FRAC      = 9;

    localparam OUT_H     = IMG_H;    // with padding=2, output = input size
    localparam OUT_W     = IMG_W;
    localparam N_TAPS    = K * K;    // 25

    localparam IMG_SIZE  = IMG_H * IMG_W;              // 784
    localparam W_SIZE    = N_FILTERS * K * K;          // 150
    localparam OUT_SIZE  = N_FILTERS * OUT_H * OUT_W;  // 4704

    // ────────────────────────────────────────
    // FSM states (no WRITE state!)
    // ────────────────────────────────────────
    localparam S_IDLE = 1'd0;
    localparam S_MAC  = 1'd1;

    reg state;

    // ────────────────────────────────────────
    // Memory arrays
    // ────────────────────────────────────────
    reg signed [15:0] img_mem [0:IMG_SIZE-1];    // input image
    reg signed [15:0] w_mem   [0:W_SIZE-1];      // weights (all 6 filters)
    reg signed [15:0] b_mem   [0:N_FILTERS-1];   // biases
    reg signed [15:0] out_mem [0:OUT_SIZE-1];     // output feature map

    initial begin
        $readmemh("conv1_input.hex",   img_mem);
        $readmemh("conv1_weights.hex", w_mem);
        $readmemh("conv1_bias.hex",    b_mem);
    end

    // Output read port
    assign out_data = out_mem[out_addr];

    // ────────────────────────────────────────
    // Loop counters
    // ────────────────────────────────────────
    reg [2:0] oc;      // output channel:  0..5
    reg [4:0] row;     // output row:      0..27
    reg [4:0] col;     // output col:      0..27

    // ────────────────────────────────────────
    // 25 parallel multipliers + adder tree
    // ────────────────────────────────────────

    // --- Tap coordinates and padding logic (all 25 taps) ---
    wire signed [5:0] tap_img_r [0:N_TAPS-1];  // signed for < 0 check
    wire signed [5:0] tap_img_c [0:N_TAPS-1];
    wire              tap_pad   [0:N_TAPS-1];   // 1 = in padding region
    wire        [9:0] tap_addr  [0:N_TAPS-1];   // image memory address
    wire signed [15:0] tap_ival [0:N_TAPS-1];   // image value (0 if padded)
    wire signed [15:0] tap_wval [0:N_TAPS-1];   // weight value
    wire signed [31:0] tap_prod [0:N_TAPS-1];   // product (Q14.18)

    genvar gi;
    generate
        for (gi = 0; gi < N_TAPS; gi = gi + 1) begin : TAP
            localparam KY = gi / K;   // kernel row for this tap (0..4)
            localparam KX = gi % K;   // kernel col for this tap (0..4)

            // Image coordinate for this tap
            assign tap_img_r[gi] = $signed({1'b0, row}) + KY - PAD;
            assign tap_img_c[gi] = $signed({1'b0, col}) + KX - PAD;

            // Padding check: outside image bounds → zero
            assign tap_pad[gi] = (tap_img_r[gi] < 0) || (tap_img_r[gi] >= IMG_H) ||
                                 (tap_img_c[gi] < 0) || (tap_img_c[gi] >= IMG_W);

            // Image address: row * 28 + col (only used when not padded)
            assign tap_addr[gi] = tap_img_r[gi][4:0] * IMG_W + tap_img_c[gi][4:0];

            // Image value: 0 in padding region, else from memory
            assign tap_ival[gi] = tap_pad[gi] ? 16'sd0 : img_mem[tap_addr[gi]];

            // Weight value: oc * 25 + tap_index
            assign tap_wval[gi] = w_mem[oc * N_TAPS + gi];

            // Product: Q7.9 × Q7.9 = Q14.18
            assign tap_prod[gi] = tap_ival[gi] * tap_wval[gi];
        end
    endgenerate

    // --- 5-level adder tree: 25 products → 1 sum ---
    // Level 1: 25 → 13  (12 pairs + 1 passthrough)
    wire signed [31:0] tree_l1 [0:12];
    generate
        for (gi = 0; gi < 12; gi = gi + 1) begin : L1
            assign tree_l1[gi] = tap_prod[gi*2] + tap_prod[gi*2 + 1];
        end
    endgenerate
    assign tree_l1[12] = tap_prod[24];  // odd one passes through

    // Level 2: 13 → 7  (6 pairs + 1 passthrough)
    wire signed [31:0] tree_l2 [0:6];
    generate
        for (gi = 0; gi < 6; gi = gi + 1) begin : L2
            assign tree_l2[gi] = tree_l1[gi*2] + tree_l1[gi*2 + 1];
        end
    endgenerate
    assign tree_l2[6] = tree_l1[12];

    // Level 3: 7 → 4  (3 pairs + 1 passthrough)
    wire signed [31:0] tree_l3 [0:3];
    generate
        for (gi = 0; gi < 3; gi = gi + 1) begin : L3
            assign tree_l3[gi] = tree_l2[gi*2] + tree_l2[gi*2 + 1];
        end
    endgenerate
    assign tree_l3[3] = tree_l2[6];

    // Level 4: 4 → 2
    wire signed [31:0] tree_l4 [0:1];
    assign tree_l4[0] = tree_l3[0] + tree_l3[1];
    assign tree_l4[1] = tree_l3[2] + tree_l3[3];

    // Level 5: 2 → 1 (final sum)
    wire signed [31:0] mac_sum;
    assign mac_sum = tree_l4[0] + tree_l4[1];

    // ────────────────────────────────────────
    // Bias + Round + Saturate + ReLU (combinational)
    // ────────────────────────────────────────
    wire signed [31:0] acc_plus_bias;
    wire signed [31:0] acc_rounded;
    wire signed [15:0] acc_q79;
    wire signed [15:0] acc_relu;

    // Bias is Q7.9 — sign-extend to 32 bits, shift left by FRAC to align to Q14.18
    assign acc_plus_bias = mac_sum + ({{16{b_mem[oc][15]}}, b_mem[oc]} <<< FRAC);

    // Round: add 0.5 LSB (= 1 << (FRAC-1) = 256) then shift right
    assign acc_rounded = (acc_plus_bias + 32'sd256) >>> FRAC;

    // Saturate to 16-bit signed range
    wire overflow_pos = (~acc_rounded[31]) && (|acc_rounded[30:15]);
    wire overflow_neg =  (acc_rounded[31]) && (~&acc_rounded[30:15]);
    assign acc_q79 = overflow_pos ? 16'sh7FFF :
                     overflow_neg ? 16'sh8000 :
                     acc_rounded[15:0];

    // ReLU
    assign acc_relu = acc_q79[15] ? 16'sd0 : acc_q79;

    // ── Output write address ──
    // Layout: channel-major → oc * 784 + row * 28 + col
    wire [12:0] wr_addr = oc * (OUT_H * OUT_W) + row * OUT_W + col;

    // ────────────────────────────────────────
    // FSM — only 2 states: IDLE and MAC
    // ────────────────────────────────────────
    always @(posedge clk) begin
        if (rst) begin
            state <= S_IDLE;
            done  <= 1'b0;
            oc    <= 0;
            row   <= 0;
            col   <= 0;
        end
        else begin
            case (state)

                S_IDLE: begin
                    done <= 1'b0;
                    if (start) begin
                        oc  <= 0;
                        row <= 0;
                        col <= 0;
                        state <= S_MAC;
                    end
                end

                // One pixel per clock: 25 MACs + bias + round + ReLU + store
                S_MAC: begin
                    // Write result (combinational path: prods → tree → bias → round → ReLU)
                    out_mem[wr_addr] <= acc_relu;

                    // Advance counters: col → row → oc
                    if (col == OUT_W - 1) begin
                        col <= 0;
                        if (row == OUT_H - 1) begin
                            row <= 0;
                            if (oc == N_FILTERS - 1) begin
                                // All 4704 pixels done
                                done  <= 1'b1;
                                state <= S_IDLE;
                            end
                            else begin
                                oc <= oc + 1;
                            end
                        end
                        else begin
                            row <= row + 1;
                        end
                    end
                    else begin
                        col <= col + 1;
                    end
                end

            endcase
        end
    end

endmodule