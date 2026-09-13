// pawnocchio_pp_prevmove, but with the move that led to the position as feature transformer (l0) input instead of
// an L1 bias. Each perspective gets up to 3 extra sparse inputs, split by whether that side made the move, with the
// squares oriented like the other inputs (vertically flipped for the side not to move, horizontally mirrored by
// that side's king). The engine stores these rows after the output layers.
//
// The loader packs the previous move into `ChessBoard::extra`, see `viribinpack::encode_prev_move`.
// Run with `--check-prev-move` to verify that encoding and the feature mapping instead of training.

use std::cell::{Cell, RefCell};

use bullet_lib::{
    game::{
        formats::bulletformat::ChessBoard,
        inputs::{SparseInputType, get_num_buckets},
        outputs::MaterialCount,
    },
    nn::{
        Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{
        ValueTrainerBuilder,
        loader::{ViriBinpackLoader, viribinpack::ViriFilter},
    },
};
use bullet_trainer::reader::DataReader;
use rand::{Rng, rng, seq::SliceRandom};
use viriformat::{
    chess::{board::Board, chessmove::Move},
    dataformat::{Filter, WDL},
};

type Optimiser = AdamW;
type OptimiserParams = AdamWParams;
const NET_NAME: &str = "pawnocchio_pp_prevmove_ft";

const DATASET: &str = "/mnt/second_disk/pawnocchio_dataset/pawnocchio-relabelled-20260626/*.vf";
const FINETUNE_DATASET: &str = "/mnt/second_disk/pawnocchio_dataset/pawnocchio-scaling-test/**/*.vf";

const SUPERBATCHES_STAGE0: usize = 100;
const SUPERBATCHES_STAGE1: usize = 800;
const SUPERBATCHES_STAGE2: usize = 200;
const L1: usize = 1024;
const L2: usize = 32;
const L3: usize = 32;
const SCALE: i32 = 400;
const Q0: i16 = 255;
const Q1: i16 = 128;
const Q: i16 = 64;
const INPUT_BUCKETS: usize = get_num_buckets(&BUCKET_LAYOUT);
const OUTPUT_BUCKETS: usize = 8;

const FT_SHIFT: usize = 8;
const FT_SHIFT_SCALE: f32 = Q0 as f32 / ((1 << FT_SHIFT) as f32);
const I8_RANGE: f32 = i8::MAX as f32 / (Q1 as f32);
const L1_RANGE: f32 = I8_RANGE * FT_SHIFT_SCALE * FT_SHIFT_SCALE;

// previous move features per perspective, appended after the other l0 inputs:
// [no previous move] ++ [moved piece x from] ++ [piece after move x to] ++ [captured piece x to]
// once for moves made by the perspective's own side (OURS) and once for the opponent's moves (THEIRS)
const PREV_MOVE_NONE: usize = 0;
const PREV_MOVE_FROM: usize = 1;
const PREV_MOVE_TO: usize = PREV_MOVE_FROM + 6 * 64;
const PREV_MOVE_CAPTURE: usize = PREV_MOVE_TO + 6 * 64;
const PREV_MOVE_INPUTS: usize = PREV_MOVE_CAPTURE + 5 * 64;
const PREV_MOVE_OURS: usize = 0;
const PREV_MOVE_THEIRS: usize = PREV_MOVE_INPUTS;
const PREV_MOVE_NNZ: usize = 3;
// how often to hide the previous move, so the net also works without one (root, null moves)
const PREV_MOVE_DROPOUT: f64 = 0.05;

#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  9, 10, 11,
    12, 13, 14, 15,
    16, 17, 18, 19,
    20, 21, 22, 23,
    24, 25, 26, 27,
    28, 29, 30, 31,
];

struct PrevMove {
    piece: usize,
    from: usize,
    to: usize,
    captured: Option<usize>,
    promotion: Option<usize>,
    castle: bool,
}

impl PrevMove {
    fn decode(pos: &ChessBoard) -> Option<Self> {
        let [a, b, c] = pos.extra();
        let bits = u32::from_le_bytes([a, b, c, 0]) as usize;
        if bits & 1 == 0 {
            return None;
        }

        Some(Self {
            piece: (bits >> 1) & 7,
            from: (bits >> 4) & 63,
            to: (bits >> 10) & 63,
            captured: (bits >> 16 & 7).checked_sub(1),
            promotion: Some(bits >> 19 & 7).filter(|&p| p != 0),
            castle: bits >> 22 & 1 != 0,
        })
    }

    fn piece_after(&self) -> usize {
        self.promotion.unwrap_or(self.piece)
    }
}

#[derive(Clone, Copy)]
struct PrevMoveInputs<I>(I);

impl<I: SparseInputType<RequiredDataType = ChessBoard>> SparseInputType for PrevMoveInputs<I> {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        self.0.num_inputs() + 2 * PREV_MOVE_INPUTS
    }

    fn max_active(&self) -> usize {
        self.0.max_active() + PREV_MOVE_NNZ
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &ChessBoard, mut f: F) {
        self.0.map_features(pos, &mut f);

        let base = self.0.num_inputs();
        let Some(mv) = PrevMove::decode(pos).filter(|_| !rng().random_bool(PREV_MOVE_DROPOUT)) else {
            f(base + PREV_MOVE_NONE, base + PREV_MOVE_NONE);
            return;
        };

        // the move squares are relative to the side to move, which is the side that did not make the move
        let stm_orient = if pos.our_ksq() % 8 > 3 { 7 } else { 0 };
        let ntm_orient = 56 ^ (if pos.opp_ksq() % 8 > 3 { 7 } else { 0 });
        let feature = |offset: usize, sq: usize| {
            (base + PREV_MOVE_THEIRS + offset + (sq ^ stm_orient), base + PREV_MOVE_OURS + offset + (sq ^ ntm_orient))
        };

        let (stm, ntm) = feature(PREV_MOVE_FROM + mv.piece * 64, mv.from);
        f(stm, ntm);
        let (stm, ntm) = feature(PREV_MOVE_TO + mv.piece_after() * 64, mv.to);
        f(stm, ntm);
        if let Some(captured) = mv.captured {
            let (stm, ntm) = feature(PREV_MOVE_CAPTURE + captured * 64, mv.to);
            f(stm, ntm);
        }
    }

    fn shorthand(&self) -> String {
        self.0.shorthand()
    }

    fn description(&self) -> String {
        self.0.description()
    }
}

fn piece_count_acceptance(board: &Board) -> f64 {
    #[rustfmt::skip]
    const DESIRED_DISTRIBUTION: [f64; 33] = [
        0.018411966423, 0.020641545085, 0.022727271053,
        0.024669162740, 0.026467201733, 0.028121406444,
        0.029631758462, 0.030998276198, 0.032220941240,
        0.033299772000, 0.034234750067, 0.035025893853,
        0.035673184944, 0.036176641754, 0.036536245870,
        0.036752015705, 0.036823932846, 0.036752015705,
        0.036536245870, 0.036176641754, 0.035673184944,
        0.035025893853, 0.034234750067, 0.033299772000,
        0.032220941240, 0.030998276198, 0.029631758462,
        0.028121406444, 0.026467201733, 0.024669162740,
        0.022727271053, 0.020641545085, 0.018411966423,
    ];

    thread_local! {
        static PIECE_COUNT_STATS: RefCell<[u64; 33]> = const { RefCell::new([0; 33]) };
        static PIECE_COUNT_TOTAL: Cell<u64> = const { Cell::new(0) };
    }

    let pc = board.pieces.occupied().count() as usize;
    let count = PIECE_COUNT_STATS.with_borrow_mut(|stats| {
        stats[pc] += 1;
        stats[pc]
    });
    let total = PIECE_COUNT_TOTAL.with(|t| {
        let total = t.get() + 1;
        t.set(total);
        total
    });
    let frequency = count as f64 / total as f64;

    let acceptance = 0.5 * DESIRED_DISTRIBUTION[pc] / frequency;
    acceptance.clamp(0., 1.)
}

fn filter(board: &Board, mv: Move, eval: i16, wdl: f32) -> bool {
    const DEFAULT_VIRI_FILTER: Filter = Filter {
        min_ply: 16,
        min_pieces: 4,
        filter_tactical: true,
        filter_check: true,
        filter_castling: true,
        max_eval: 10000,
        max_eval_incorrectness: 2500,
        random_fen_skipping: true,
        random_fen_skip_probability: 0.15,

        wdl_filtered: false,

        wdl_model_params_a: [0.0; 4],
        wdl_model_params_b: [0.0; 4],
        material_min: 17,
        material_max: 78,
        mom_target: 58,
        wdl_heuristic_scale: 1.0,
    };
    let mut rng = rng();
    let wdl = match wdl {
        1.0 => WDL::Win,
        0.5 => WDL::Draw,
        0.0 => WDL::Loss,
        _ => unreachable!(),
    };

    !DEFAULT_VIRI_FILTER.should_filter(mv, eval as i32, board, wdl, &mut rng)
        && rng.random_bool(piece_count_acceptance(board))
}

#[path = "pawn_pawn_masked.rs"]
mod inputs;

use inputs::pawn_pawn_inputs;

/// Checks the previous move encoding (the moved or promoted opponent piece must be on the to square and, except
/// for castling, the from square must be empty) and that the previous move features stay in their range.
fn check_prev_move<I: SparseInputType<RequiredDataType = ChessBoard>>(dataset: &[String], inputs: &PrevMoveInputs<I>) {
    const PIECES: &[u8; 6] = b"PNBRQK";
    const POSITIONS: usize = 1_000_000;

    let strs: Vec<&str> = dataset.iter().map(String::as_str).collect();
    let loader = ViriBinpackLoader::new_concat_multiple(&strs, 64, 4, ViriFilter::Custom(filter));
    let base = inputs.0.num_inputs();

    let (mut checked, mut missing, mut bad, mut shown) = (0, 0, 0, 0);
    loader.read_chunks(0, |chunk| {
        for pos in chunk {
            checked += 1;

            let mut move_features = 0;
            inputs.map_features(pos, |stm, ntm| {
                assert!(stm < inputs.num_inputs() && ntm < inputs.num_inputs());
                assert_eq!(stm >= base, ntm >= base);
                move_features += usize::from(stm >= base);
            });
            assert!((1..=PREV_MOVE_NNZ).contains(&move_features));

            let Some(mv) = PrevMove::decode(pos) else {
                missing += 1;
                continue;
            };

            let mut grid = [b'.'; 64];
            for (pc, sq) in *pos {
                let c = PIECES[usize::from(pc & 7)];
                grid[usize::from(sq)] = if pc & 8 > 0 { c.to_ascii_lowercase() } else { c };
            }

            // for (DFRC) castling the king may not move at all, or the rook may land on the king's from square
            let ok = grid[mv.to] == PIECES[mv.piece_after()].to_ascii_lowercase()
                && (mv.castle || grid[mv.from] == b'.')
                && (!mv.castle || mv.piece == 5);
            bad += usize::from(!ok);

            if shown < 3 || (!ok && bad <= 5) {
                shown += 1;
                let sq = |s: usize| format!("{}{}", (b'a' + (s % 8) as u8) as char, s / 8 + 1);
                println!("side to move = uppercase, previous move by lowercase, ok = {ok}");
                for rank in (0..8).rev() {
                    println!("{}", std::str::from_utf8(&grid[rank * 8..rank * 8 + 8]).unwrap());
                }
                println!(
                    "{} {} -> {}, captured {:?}, promotion {:?}\n",
                    PIECES[mv.piece] as char,
                    sq(mv.from),
                    sq(mv.to),
                    mv.captured.map(|p| PIECES[p] as char),
                    mv.promotion.map(|p| PIECES[p] as char),
                );
            }
        }
        checked >= POSITIONS
    });

    println!("checked {checked} positions: {missing} without previous move, {bad} inconsistent");
}

fn main() {
    let dataset = |g| {
        let paths = glob::glob(g).expect("successfully found dataset").map(|f| f.unwrap()).collect::<Vec<_>>();
        let mut filenames = paths.iter().map(|f| f.to_str().unwrap().to_owned()).collect::<Vec<_>>();
        filenames.shuffle(&mut rng());
        filenames
    };
    let full_dataset = dataset(DATASET);
    let finetune_dataset = dataset(FINETUNE_DATASET);
    assert!(!full_dataset.is_empty() && !finetune_dataset.is_empty(), "dataset not found");

    let inputs =
        PrevMoveInputs(pawn_pawn_inputs::PawnPawnInputs::new(BUCKET_LAYOUT, pawn_pawn_inputs::three_file_band_mask()));

    if std::env::args().any(|arg| arg == "--check-prev-move") {
        check_prev_move(&full_dataset, &inputs);
        return;
    }

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(Optimiser::default())
        .inputs(inputs)
        .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w")
                .transform(|_, weights| {
                    let pp_threats =
                        pawn_pawn_inputs::PawnPawnInputs::TOTAL_PAIRS + pawn_pawn_inputs::PawnPawnInputs::TOTAL_THREATS;
                    let shared = weights[pp_threats * L1..(pp_threats + 768) * L1].repeat(INPUT_BUCKETS);
                    // explicit end, the previous move rows follow the buckets
                    let bucketed = &weights[(pp_threats + 768) * L1..(pp_threats + 768 * (1 + INPUT_BUCKETS)) * L1];
                    bucketed.iter().zip(shared).map(|(&a, b)| a + b).collect()
                })
                .round()
                .quantise::<i16>(Q0),
            SavedFormat::id("l0w")
                .transform(|_, weights| {
                    let pp_threats =
                        pawn_pawn_inputs::PawnPawnInputs::TOTAL_PAIRS + pawn_pawn_inputs::PawnPawnInputs::TOTAL_THREATS;
                    let clip = i8::MAX as f32 / Q0 as f32;
                    weights[0..pp_threats * L1].iter().map(|f| f.clamp(-clip, clip)).collect()
                })
                .round()
                .quantise::<i8>(Q0),
            SavedFormat::id("l0b").round().quantise::<i16>(Q0),
            SavedFormat::id("l1w")
                .transform(|_, weights| weights.iter().map(|f| f / (FT_SHIFT_SCALE * FT_SHIFT_SCALE)).collect())
                .round()
                .quantise::<i8>(Q1),
            SavedFormat::id("l1b").round().quantise::<i32>(Q as i32 * 256),
            SavedFormat::id("l2w").round().quantise::<i32>(Q as i32),
            SavedFormat::id("l2b").round().quantise::<i32>((Q as i32).pow(3)),
            SavedFormat::id("l3w").round().quantise::<i32>(Q as i32),
            SavedFormat::id("l3b").round().quantise::<i32>((Q as i32).pow(4)),
            // previous move rows, the engine expects them after the output layers
            SavedFormat::id("l0w")
                .transform(|_, weights| {
                    let start = (pawn_pawn_inputs::PawnPawnInputs::TOTAL_PAIRS
                        + pawn_pawn_inputs::PawnPawnInputs::TOTAL_THREATS
                        + 768 * (1 + INPUT_BUCKETS))
                        * L1;
                    assert_eq!(weights.len() - start, 2 * PREV_MOVE_INPUTS * L1);
                    weights[start..].to_vec()
                })
                .round()
                .quantise::<i16>(Q0),
        ])
        .build_custom(|builder, (stm_inputs, ntm_inputs, output_buckets), target| {
            let l0 = builder.new_affine("l0", inputs.num_inputs(), L1);

            let l1 = builder.new_affine("l1", L1, OUTPUT_BUCKETS * L2);
            let l2 = builder.new_affine("l2", L2 * 2, OUTPUT_BUCKETS * L3);
            let l3 = builder.new_affine("l3", L3, OUTPUT_BUCKETS);

            let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
            let stm_hidden = ft(stm_inputs, 0, L1 / 2) * ft(stm_inputs, L1 / 2, L1);
            let ntm_hidden = ft(ntm_inputs, 0, L1 / 2) * ft(ntm_inputs, L1 / 2, L1);
            let l0_out = stm_hidden.concat(ntm_hidden);

            let ones_l1_vec = builder.new_constant(Shape::new(1, L1), &[1.0 / L1 as f32; L1]);
            let l0_out_norm = ones_l1_vec.matmul(l0_out);

            let l1_out = l1.forward(l0_out).select(output_buckets);
            let hl2 = l1_out.concat(l1_out.abs_pow(2.0)).crelu();

            let l2_out = l2.forward(hl2).select(output_buckets);
            let hl3 = l2_out.crelu();

            let l3_out = l3.forward(hl3).select(output_buckets);

            let loss = l3_out.sigmoid().squared_error(target);

            let loss = loss + 0.005 * l0_out_norm;

            (l3_out, loss)
        });
    let l0_clip = OptimiserParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", l0_clip);

    let l1_clip = OptimiserParams { max_weight: L1_RANGE, min_weight: -L1_RANGE, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l1w", l1_clip);

    const WARMUP_SBS: usize = SUPERBATCHES_STAGE0 / 2;
    const COOLDOWN_SBS: usize = SUPERBATCHES_STAGE0 - WARMUP_SBS;
    let stage0_schedule = TrainingSchedule {
        net_id: NET_NAME.to_string() + "_stage0",
        eval_scale: SCALE as f32,
        steps: TrainingSteps {
            batch_size: 16_384 * 8,
            batches_per_superbatch: 6104 / 8,
            start_superbatch: 1,
            end_superbatch: SUPERBATCHES_STAGE0,
        },
        wdl_scheduler: wdl::ConstantWDL { value: 0.2 },
        lr_scheduler: lr::Sequence {
            first: lr::LinearDecayLR { initial_lr: 1e-4, final_lr: 5e-3, final_superbatch: WARMUP_SBS },
            second: lr::LinearDecayLR { initial_lr: 5e-3, final_lr: 1e-4, final_superbatch: COOLDOWN_SBS },
            first_scheduler_final_superbatch: WARMUP_SBS,
        },
        save_rate: 100,
    };
    let stage1_schedule = TrainingSchedule {
        net_id: NET_NAME.to_string() + "_stage1",
        eval_scale: SCALE as f32,
        steps: TrainingSteps {
            batch_size: 16_384 * 8,
            batches_per_superbatch: 6104 / 8,
            start_superbatch: 1,
            end_superbatch: SUPERBATCHES_STAGE1,
        },
        wdl_scheduler: wdl::LinearWDL { start: 0.2, end: 0.5 },
        lr_scheduler: lr::LinearDecayLR { initial_lr: 1e-3, final_lr: 1e-6, final_superbatch: SUPERBATCHES_STAGE1 },
        save_rate: 100,
    };
    let stage2_schedule = TrainingSchedule {
        net_id: NET_NAME.to_string() + "_stage2",
        eval_scale: SCALE as f32,
        steps: TrainingSteps {
            batch_size: 16_384 * 8,
            batches_per_superbatch: 6104 / 8,
            start_superbatch: 1,
            end_superbatch: SUPERBATCHES_STAGE2,
        },
        wdl_scheduler: wdl::ConstantWDL { value: 1.0 },
        lr_scheduler: lr::LinearDecayLR { initial_lr: 1e-5, final_lr: 1e-7, final_superbatch: SUPERBATCHES_STAGE2 },
        save_rate: 100,
    };

    let loader = |dataset: &[String]| {
        let strs: Vec<&str> = dataset.iter().map(|s| s.as_str()).collect();
        ViriBinpackLoader::new_concat_multiple(&strs, 8192, 16, ViriFilter::Custom(filter))
    };
    let settings =
        LocalSettings { threads: 32, test_set: None, output_directory: "checkpoints", batch_queue_size: 1024 };

    trainer.run(&stage0_schedule, &settings, &loader(&full_dataset));
    trainer.run(&stage1_schedule, &settings, &loader(&full_dataset));
    trainer.run(&stage2_schedule, &settings, &loader(&finetune_dataset));

    // no previous move for these, so they exercise the "none" feature
    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1",
        "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ] {
        let eval = trainer.eval(fen);
        println!("FEN: {fen}");
        println!("EVAL: {}", 400.0 * eval);
    }
}
