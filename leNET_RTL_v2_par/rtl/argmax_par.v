// ============================================================
// argmax_par.v — Parallel Comparator Tree Argmax
// ============================================================
// Loads 10 values from upstream, then finds the maximum
// and its index using a 4-level comparator tree.
//
// Latency: 10 (load) + 1 (compare) = 11 cycles
// ============================================================

module argmax_par (
    input  wire        clk,
    input  wire        rst,
    input  wire        start,
    output reg         done,

    // Input read port (reads FC3 output)
    output reg  [12:0] in_addr,
    input  wire [15:0] in_data,

    output reg  [3:0]  digit
);

    localparam N = 10;

    localparam S_IDLE    = 2'd0;
    localparam S_LOAD    = 2'd1;
    localparam S_COMPARE = 2'd2;

    reg [1:0] state;
    reg [3:0] load_cnt;

    // Local registers for all 10 scores
    reg signed [15:0] scores [0:N-1];

    // ────────────────────────────────────────
    // 4-level comparator tree (combinational)
    // Each comparator outputs {value, index}
    // ────────────────────────────────────────

    // Level 1: 10 → 5  (5 pairs)
    wire signed [15:0] l1_val [0:4];
    wire        [3:0]  l1_idx [0:4];

    genvar gi;
    generate
        for (gi = 0; gi < 5; gi = gi + 1) begin : CMP_L1
            assign l1_val[gi] = (scores[gi*2] >= scores[gi*2+1]) ? scores[gi*2]   : scores[gi*2+1];
            assign l1_idx[gi] = (scores[gi*2] >= scores[gi*2+1]) ? (gi*2)         : (gi*2+1);
        end
    endgenerate

    // Level 2: 5 → 3  (2 pairs + 1 passthrough)
    wire signed [15:0] l2_val [0:2];
    wire        [3:0]  l2_idx [0:2];

    assign l2_val[0] = (l1_val[0] >= l1_val[1]) ? l1_val[0] : l1_val[1];
    assign l2_idx[0] = (l1_val[0] >= l1_val[1]) ? l1_idx[0] : l1_idx[1];
    assign l2_val[1] = (l1_val[2] >= l1_val[3]) ? l1_val[2] : l1_val[3];
    assign l2_idx[1] = (l1_val[2] >= l1_val[3]) ? l1_idx[2] : l1_idx[3];
    assign l2_val[2] = l1_val[4];   // passthrough
    assign l2_idx[2] = l1_idx[4];

    // Level 3: 3 → 2  (1 pair + 1 passthrough)
    wire signed [15:0] l3_val [0:1];
    wire        [3:0]  l3_idx [0:1];

    assign l3_val[0] = (l2_val[0] >= l2_val[1]) ? l2_val[0] : l2_val[1];
    assign l3_idx[0] = (l2_val[0] >= l2_val[1]) ? l2_idx[0] : l2_idx[1];
    assign l3_val[1] = l2_val[2];
    assign l3_idx[1] = l2_idx[2];

    // Level 4: 2 → 1  (final winner)
    wire signed [15:0] winner_val;
    wire        [3:0]  winner_idx;

    assign winner_val = (l3_val[0] >= l3_val[1]) ? l3_val[0] : l3_val[1];
    assign winner_idx = (l3_val[0] >= l3_val[1]) ? l3_idx[0] : l3_idx[1];

    // ────────────────────────────────────────
    // FSM
    // ────────────────────────────────────────
    always @(posedge clk) begin
        if (rst) begin
            state    <= S_IDLE;
            done     <= 1'b0;
            load_cnt <= 0;
            in_addr  <= 0;
            digit    <= 0;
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

                // Load all 10 scores (same pipeline as fc_par LOAD)
                S_LOAD: begin
                    if (load_cnt > 0) begin
                        scores[load_cnt - 1] <= $signed(in_data);
                    end

                    if (load_cnt == N) begin
                        state <= S_COMPARE;
                    end
                    else begin
                        in_addr  <= load_cnt;
                        load_cnt <= load_cnt + 1;
                    end
                end

                // Comparator tree resolves in 1 cycle (combinational)
                S_COMPARE: begin
                    digit <= winner_idx;
                    done  <= 1'b1;
                    state <= S_IDLE;
                end

            endcase
        end
    end

endmodule