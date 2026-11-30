// ============================================================
// conv2_par.v — Conv2 Parallel MAC Engine (25 MACs)
// ============================================================
// Input:   14×14×6   feature map  (Q7.9, from Pool1)
// Output:  10×10×16  feature map  (Q7.9, after ReLU)
// Kernel:  5×5×6, padding=0, stride=1, 16 output channels
//
// Architecture:
//   Phase 1 — LOAD: copy 1,176 values from upstream port into local memory
//   Phase 2 — MAC:  25 parallel multipliers, iterate over 6 input channels
//             On last channel (ic==5): bias + round + ReLU + store (merged)
//
// Each output pixel: 6 cycles (one per input channel)
// Total MAC cycles:  16 × 10 × 10 × 6 = 9,600
// Total with load:   1,176 + 9,600 = 10,776 cycles
//
// Resources: 25 multipliers, 24 adders, ~10 KB reg
// ============================================================

module conv2_par (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    output reg         done,

    // Input read port (reads from Pool1 output)
    output reg  [12:0] in_addr,
    input  wire [15:0] in_data,

    // Output read port (downstream reads results)
    input  wire [12:0] out_addr,
    output wire [15:0] out_data
);

    // ────────────────────────────────────────
    // Parameters
    // ────────────────────────────────────────
    localparam IN_H      = 14;
    localparam IN_W      = 14;
    localparam IN_CH     = 6;
    localparam K         = 5;
    localparam OUT_CH    = 16;
    localparam FRAC      = 9;

    localparam OUT_H     = IN_H - K + 1;   // 10
    localparam OUT_W     = IN_W - K + 1;   // 10
    localparam N_TAPS    = K * K;           // 25

    localparam IN_SIZE   = IN_CH * IN_H * IN_W;    // 1176
    localparam W_SIZE    = OUT_CH * IN_CH * K * K;  // 2400
    localparam OUT_SIZE  = OUT_CH * OUT_H * OUT_W;  // 1600

    // ────────────────────────────────────────
    // FSM states
    // ────────────────────────────────────────
    localparam S_IDLE = 2'd0;
    localparam S_LOAD = 2'd1;   // copy input feature map locally
    localparam S_MAC  = 2'd2;

    reg [1:0] state;

    // ────────────────────────────────────────
    // Local input buffer + weight/bias memory
    // ────────────────────────────────────────
    reg signed [15:0] in_mem [0:IN_SIZE-1];     // local copy of Pool1 output
    reg signed [15:0] w_mem  [0:W_SIZE-1];      // weights
    reg signed [15:0] b_mem  [0:OUT_CH-1];      // biases
    reg signed [15:0] out_mem[0:OUT_SIZE-1];     // output feature map

    initial begin
        $readmemh("conv2_weights.hex", w_mem);
        $readmemh("conv2_bias.hex",    b_mem);
    end

    assign out_data = out_mem[out_addr];

    // ────────────────────────────────────────
    // Load counter
    // ────────────────────────────────────────
    reg [10:0] load_cnt;   // 0..1175

    // ────────────────────────────────────────
    // MAC loop counters
    // ────────────────────────────────────────
    reg [4:0] oc;      // output channel:  0..15
    reg [3:0] row;     // output row:      0..9
    reg [3:0] col;     // output col:      0..9
    reg [2:0] ic;      // input channel:   0..5

    // ────────────────────────────────────────
    // Accumulator (persists across 6 input channels)
    // ────────────────────────────────────────
    reg signed [31:0] acc;

    // ────────────────────────────────────────
    // 25 parallel multipliers
    // ────────────────────────────────────────
    wire signed [15:0] tap_ival [0:N_TAPS-1];
    wire signed [15:0] tap_wval [0:N_TAPS-1];
    wire signed [31:0] tap_prod [0:N_TAPS-1];

    genvar gi;
    generate
        for (gi = 0; gi < N_TAPS; gi = gi + 1) begin : TAP
            localparam KY = gi / K;
            localparam KX = gi % K;

            // Input address: ic * 196 + (row+ky) * 14 + (col+kx)
            // No padding — all positions valid
            wire [10:0] i_addr = ic * (IN_H * IN_W) + (row + KY) * IN_W + (col + KX);
            assign tap_ival[gi] = in_mem[i_addr];

            // Weight address: oc * 150 + ic * 25 + ky * 5 + kx
            wire [11:0] w_addr = oc * (IN_CH * N_TAPS) + ic * N_TAPS + gi;
            assign tap_wval[gi] = w_mem[w_addr];

            assign tap_prod[gi] = tap_ival[gi] * tap_wval[gi];
        end
    endgenerate

    // --- 5-level adder tree ---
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
    wire signed [31:0] acc_final     = acc + mac_sum;  // accumulate this channel
    wire signed [31:0] acc_plus_bias = acc_final + ({{16{b_mem[oc][15]}}, b_mem[oc]} <<< FRAC);
    wire signed [31:0] acc_rounded   = (acc_plus_bias + 32'sd256) >>> FRAC;

    wire overflow_pos = (~acc_rounded[31]) && (|acc_rounded[30:15]);
    wire overflow_neg =  (acc_rounded[31]) && (~&acc_rounded[30:15]);
    wire signed [15:0] acc_q79 = overflow_pos ? 16'sh7FFF :
                                 overflow_neg ? 16'sh8000 :
                                 acc_rounded[15:0];
    wire signed [15:0] acc_relu = acc_q79[15] ? 16'sd0 : acc_q79;

    // Output write address
    wire [12:0] wr_addr = oc * (OUT_H * OUT_W) + row * OUT_W + col;

    // ────────────────────────────────────────
    // FSM
    // ────────────────────────────────────────
    always @(posedge clk) begin
        if (rst) begin
            state    <= S_IDLE;
            done     <= 1'b0;
            load_cnt <= 0;
            oc       <= 0;
            row      <= 0;
            col      <= 0;
            ic       <= 0;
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

                // ── LOAD: copy Pool1 output into local memory ──
                // Takes 1,176 cycles. Read port has 1-cycle latency:
                //   cycle N: set in_addr = N
                //   cycle N+1: in_data is valid, store to in_mem[N-1]
                S_LOAD: begin
                    if (load_cnt > 0) begin
                        in_mem[load_cnt - 1] <= $signed(in_data);
                    end

                    if (load_cnt == IN_SIZE) begin
                        // All loaded (last store happened this cycle)
                        oc    <= 0;
                        row   <= 0;
                        col   <= 0;
                        ic    <= 0;
                        acc   <= 0;
                        state <= S_MAC;
                    end
                    else begin
                        in_addr  <= load_cnt;
                        load_cnt <= load_cnt + 1;
                    end
                end

                // ── MAC: 6 cycles per output pixel ──
                S_MAC: begin
                    if (ic == IN_CH - 1) begin
                        // Last input channel — write result (FSM optimization: no WRITE state)
                        out_mem[wr_addr] <= acc_relu;

                        // Advance pixel/filter counters
                        if (col == OUT_W - 1) begin
                            col <= 0;
                            if (row == OUT_H - 1) begin
                                row <= 0;
                                if (oc == OUT_CH - 1) begin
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

                        ic  <= 0;
                        acc <= 0;
                    end
                    else begin
                        // Intermediate channel — accumulate and advance ic
                        acc <= acc + mac_sum;
                        ic  <= ic + 1;
                    end
                end

            endcase
        end
    end

endmodule