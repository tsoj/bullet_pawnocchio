use std::{
    fs::File,
    io::{BufReader, Cursor},
    sync::mpsc::{self, SyncSender},
};

use crate::game::formats::bulletformat::ChessBoard;

use super::rng::SimpleRand;

use bullet_trainer::reader::DataReader;
use viriformat::chess::piece::{Colour, PieceType};
pub use viriformat::{
    chess::{board::Board, chessmove::Move},
    dataformat::{Filter, Game, WDL},
};

#[derive(Clone)]
pub enum ViriFilter {
    Builtin(Filter),
    Custom(fn(&Board, Move, i16, f32) -> bool),
}

impl From<Filter> for ViriFilter {
    fn from(value: Filter) -> Self {
        Self::Builtin(value)
    }
}

#[derive(Clone)]
pub struct ViriBinpackLoader {
    file_paths: Vec<String>,
    buffer_size: usize,
    threads: usize,
    filter: ViriFilter,
}

impl ViriBinpackLoader {
    pub fn new(path: &str, buffer_size_mb: usize, threads: usize, filter: impl Into<ViriFilter>) -> Self {
        Self::new_concat_multiple(&[path], buffer_size_mb, threads, filter)
    }

    pub fn new_concat_multiple(
        paths: &[&str],
        buffer_size_mb: usize,
        threads: usize,
        filter: impl Into<ViriFilter>,
    ) -> Self {
        Self {
            file_paths: paths.iter().map(|x| x.to_string()).collect(),
            buffer_size: buffer_size_mb * 1024 * 1024 / std::mem::size_of::<ChessBoard>() / 2,
            threads,
            filter: filter.into(),
        }
    }
}

impl DataReader<ChessBoard> for ViriBinpackLoader {
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, _: usize, mut f: F) {
        let mut shuffle_buffer = Vec::new();
        shuffle_buffer.reserve_exact(self.buffer_size);

        let file_paths = self.file_paths.clone();
        let buffer_size = self.buffer_size;
        let threads = self.threads;
        let filter = self.filter.clone();

        let (sender, receiver) = mpsc::sync_channel::<Vec<Vec<u8>>>(4);
        let (msg_sender, msg_receiver) = mpsc::sync_channel::<bool>(1);

        std::thread::spawn(move || {
            let mut games = Vec::new();

            'dataloading: loop {
                for file_path in &file_paths {
                    let mut reader = BufReader::new(File::open(file_path.as_str()).unwrap());

                    loop {
                        let mut buf = Vec::new();
                        if Game::deserialise_fast_into_buffer(&mut reader, &mut buf).is_err() {
                            break;
                        }

                        games.push(buf);

                        if games.len().is_multiple_of(8192 * threads) {
                            if msg_receiver.try_recv().unwrap_or(false) || sender.send(games).is_err() {
                                break 'dataloading;
                            }

                            games = Vec::new();
                        }
                    }
                }
            }
        });

        let (game_sender, game_receiver) = mpsc::sync_channel::<Vec<ChessBoard>>(4 * self.threads);
        let (game_msg_sender, game_msg_receiver) = mpsc::sync_channel::<bool>(1);

        std::thread::spawn(move || {
            'dataloading: while let Ok(games) = receiver.recv() {
                if game_msg_receiver.try_recv().unwrap_or(false) {
                    msg_sender.send(true).unwrap();
                    break 'dataloading;
                }

                convert_buffer(threads, &game_sender, &games, &filter);
            }
        });

        let (buffer_sender, buffer_receiver) = mpsc::sync_channel::<Vec<ChessBoard>>(0);
        let (buffer_msg_sender, buffer_msg_receiver) = mpsc::sync_channel::<bool>(1);

        std::thread::spawn(move || {
            'dataloading: while let Ok(game) = game_receiver.recv() {
                if buffer_msg_receiver.try_recv().unwrap_or(false) {
                    game_msg_sender.send(true).unwrap();
                    break 'dataloading;
                }

                if shuffle_buffer.len() + game.len() < shuffle_buffer.capacity() {
                    shuffle_buffer.extend_from_slice(&game);
                } else {
                    let diff = shuffle_buffer.capacity() - shuffle_buffer.len();
                    if diff > 0 {
                        shuffle_buffer.extend_from_slice(&game[..diff]);
                    }

                    shuffle(&mut shuffle_buffer);

                    if buffer_msg_receiver.try_recv().unwrap_or(false) || buffer_sender.send(shuffle_buffer).is_err() {
                        game_msg_sender.send(true).unwrap();
                        break 'dataloading;
                    }

                    shuffle_buffer = Vec::new();
                    shuffle_buffer.reserve_exact(buffer_size);
                    shuffle_buffer.extend_from_slice(&game[diff..]);
                }
            }
        });

        'dataloading: while let Ok(shuffle_buffer) = buffer_receiver.recv() {
            if f(&shuffle_buffer) {
                buffer_msg_sender.send(true).unwrap();
                break 'dataloading;
            }
        }

        drop(buffer_receiver);
    }
}

fn convert_buffer(threads: usize, sender: &SyncSender<Vec<ChessBoard>>, games: &[Vec<u8>], filter: &ViriFilter) {
    let chunk_size = games.len().div_ceil(threads);

    std::thread::scope(|s| {
        for chunk in games.chunks(chunk_size) {
            let this_sender = sender.clone();
            s.spawn(move || {
                let mut buffer = Vec::new();

                let mut reusable = Vec::new();
                for game_bytes in chunk {
                    let game = Game::deserialise_from(&mut Cursor::new(game_bytes), reusable).unwrap();
                    parse_into_buffer(&game, &mut buffer, filter);
                    reusable = game.moves;
                }

                this_sender.send(buffer)
            });
        }
    });
}

/// Packs `mv`, played in `board`, into the spare bytes of a bulletformat `ChessBoard`, oriented like the
/// position after the move (i.e. vertically flipped when white made the move). Bit layout (little endian):
/// - 0: a previous move is present
/// - 1..=3: moved piece type
/// - 4..=9: from square
/// - 10..=15: to square (king destination for castling)
/// - 16..=18: captured piece type + 1 (0 = no capture)
/// - 19..=21: promotion piece type (0 = no promotion)
/// - 22: castling
pub fn encode_prev_move(board: &Board, mv: Move) -> [u8; 3] {
    let flip = if board.turn() == Colour::White { 56 } else { 0 };
    let moved = board.piece_at(mv.from()).expect("no piece on from square").piece_type();
    let captured = if mv.is_ep() {
        Some(PieceType::Pawn)
    } else if mv.is_castle() {
        None
    } else {
        board.piece_at(mv.to()).map(|piece| piece.piece_type())
    };

    let bits = 1
        | (moved as u32) << 1
        | (mv.from().index() as u32 ^ flip) << 4
        | (mv.history_to_square().index() as u32 ^ flip) << 10
        | captured.map_or(0, |piece| piece as u32 + 1) << 16
        | mv.promotion_type().map_or(0, |piece| piece as u32) << 19
        | u32::from(mv.is_castle()) << 22;

    let [a, b, c, _] = bits.to_le_bytes();
    [a, b, c]
}

fn parse_into_buffer(game: &Game, buffer: &mut Vec<ChessBoard>, filter: &ViriFilter) {
    let mut rng = rand::rng();
    let (mut board, _, wdl, _) = game.initial_position.unpack();
    let outcome = WDL::from_packed(wdl);
    let mut prev_move = [0; 3];

    for (mv, eval) in &game.moves {
        let mv = *mv;
        let eval = eval.get();

        let keep = match filter {
            ViriFilter::Builtin(filter) => !filter.should_filter(mv, i32::from(eval), &board, outcome, &mut rng),
            ViriFilter::Custom(filter) => filter(&board, mv, eval, f32::from(wdl) / 2.0),
        };

        if keep {
            let mut bulletformat = board.to_bulletformat(wdl, eval).unwrap();
            bulletformat.extra = prev_move;
            buffer.push(bulletformat);
        }

        prev_move = encode_prev_move(&board, mv);
        board.make_move_simple(mv);
    }
}

fn shuffle(data: &mut [ChessBoard]) {
    let mut rng = SimpleRand::with_seed();

    for i in (0..data.len()).rev() {
        let idx = rng.rng() as usize % (i + 1);
        data.swap(idx, i);
    }
}
