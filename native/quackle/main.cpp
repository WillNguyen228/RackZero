// SPDX-License-Identifier: GPL-3.0-or-later
//
// Quackle static-player bridge.
//
//   quackle_bridge [lexicon.dawg] [--top N] [--serve]
//
// Input per position (whitespace separated): 225 board cells ('.' empty,
// 'A'-'Z' tile, 'a'-'z' blank), rack ('A'-'Z', '?'), bag size.
//
// Default output (one-shot, unchanged): the best move by Quackle's static
// score-plus-leave equity, as one PLACE/EXCHANGE/PASS block.
// --top N: "MOVES k", then for each of the k <= N best moves in equity order a
// line "EQUITY e" followed by its block.
// --serve: answer positions until end of input; every answer (or "ERROR msg")
// ends with a line "END" and is flushed, so one process serves many requests.
// --sim SECONDS: play Quackle's championship player (Smart Bogowin: 2-ply
// simulation over sampled opponent racks and draws, chosen by win probability;
// exact endgame player when the bag is empty) with SECONDS per turn instead of
// the static player. Each request then also carries the unseen tiles (bag plus
// opponent rack; '?' blank; "-" if none) and both scores:
//   <cells> <rack> <bag size> <unseen> <own score> <opponent score>
// and the answer is "MOVES 1", "EQUITY e" and the chosen move's block.
// --movegen: rules only, no evaluation. Answer every legal placement (exchanges and
// the pass are left to the caller) as "MOVES n" and one line per move:
//   <row> <col> <direction 0=across 1=down> <full word> <blank offsets, comma list or -> <score>
// Blank offsets index the full word (tiles already on the board included).
// A --movegen request may add "<limit> <score|mixed>": then only RackZero's candidate
// shortlist is answered (rackzero.search.shortlist, same rules: top by score, for
// "mixed" half by score and half by score + RackZero's heuristic leave formula, the
// pass and the largest exchange always kept), exchanges as "E <letters>", pass as "P".
// Placements are first put in a fixed neutral order (direction, row, column, tiles),
// so ties never depend on Quackle's own evaluation.
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "alphabetparameters.h"
#include "board.h"
#include "bogowinplayer.h"
#include "boardparameters.h"
#include "datamanager.h"
#include "evaluator.h"
#include "game.h"
#include "generator.h"
#include "lexiconparameters.h"
#include "strategyparameters.h"

namespace {

void setup(Quackle::DataManager& data, const std::string& lexicon) {
    // Upstream's default EnglishBoard is a nonstandard 13x17 demonstration layout.
    auto* layout = new Quackle::BoardParameters;
    for (const auto& cell : std::vector<std::pair<int, int>>{
             {0,0},{0,7},{0,14},{7,0},{7,14},{14,0},{14,7},{14,14}})
        layout->setWordMultiplier(cell.first, cell.second, Quackle::BoardParameters::tws);
    for (int i = 1; i <= 4; ++i)
        for (const auto& cell : std::vector<std::pair<int, int>>{
                 {i,i},{i,14-i},{14-i,i},{14-i,14-i}})
            layout->setWordMultiplier(cell.first, cell.second, Quackle::BoardParameters::dws);
    layout->setWordMultiplier(7, 7, Quackle::BoardParameters::dws);
    for (const auto& cell : std::vector<std::pair<int, int>>{
             {1,5},{1,9},{5,1},{5,5},{5,9},{5,13},{9,1},{9,5},{9,9},{9,13},{13,5},{13,9}})
        layout->setLetterMultiplier(cell.first, cell.second, Quackle::BoardParameters::tls);
    for (const auto& cell : std::vector<std::pair<int, int>>{
             {0,3},{0,11},{2,6},{2,8},{3,0},{3,7},{3,14},{6,2},{6,6},{6,8},{6,12},
             {7,3},{7,11},{8,2},{8,6},{8,8},{8,12},{11,0},{11,7},{11,14},
             {12,6},{12,8},{14,3},{14,11}})
        layout->setLetterMultiplier(cell.first, cell.second, Quackle::BoardParameters::dls);
    data.setBoardParameters(layout);
    data.setAppDataDirectory("third_party/quackle/data");
    data.setUserDataDirectory("target/quackle");
    data.lexiconParameters()->loadDawg(lexicon);
    if (!data.lexiconParameters()->hasDawg())
        throw std::runtime_error("Demo lexicon not built");
    data.strategyParameters()->initialize("default_english");
    if (!data.strategyParameters()->hasWorths() || !data.strategyParameters()->hasSyn2())
        throw std::runtime_error("Quackle rack-leave strategy data unavailable");
    data.setEvaluator(new Quackle::ScorePlusLeaveEvaluator);
}

void writeMove(std::ostream& out, Quackle::DataManager& data, const Quackle::Move& move,
               const std::string& rackText) {
    auto* alphabet = data.alphabetParameters();
    if (!std::isfinite(move.equity)) throw std::runtime_error("Invalid engine equity");
    std::vector<bool> used(rackText.size(), false);
    auto rackIndex = [&](char letter) {
        for (std::size_t j = 0; j < rackText.size(); ++j) {
            if (!used[j] && rackText[j] == letter) {
                used[j] = true;
                return static_cast<int>(j);
            }
        }
        throw std::runtime_error("Engine move does not match rack");
    };
    if (move.action == Quackle::Move::Place) {
        struct Placement { int row, col, index; char letter; bool blank; };
        std::vector<Placement> placements;
        int offset = 0;
        for (auto letter : move.tiles()) {
            int row = move.startrow + (move.horizontal ? 0 : offset);
            int col = move.startcol + (move.horizontal ? offset : 0);
            ++offset;
            if (Quackle::Move::isAlreadyOnBoard(letter)) continue;
            bool blank = alphabet->isBlankLetter(letter);
            auto decoded = alphabet->userVisible(alphabet->clearBlankness(letter));
            if (decoded.size() != 1) throw std::runtime_error("Non-English engine tile");
            placements.push_back({row, col, rackIndex(blank ? '?' : decoded[0]), decoded[0], blank});
        }
        out << "PLACE " << move.score << " " << move.equity << " " << placements.size() << "\n";
        for (const auto& p : placements)
            out << p.row << " " << p.col << " " << p.index << " " << p.letter << " " << p.blank << "\n";
    } else if (move.action == Quackle::Move::Exchange) {
        std::vector<int> indexes;
        for (auto letter : move.tiles()) {
            auto decoded = alphabet->userVisible(letter);
            if (decoded.size() != 1) throw std::runtime_error("Invalid exchange tile");
            indexes.push_back(rackIndex(decoded[0]));
        }
        out << "EXCHANGE " << indexes.size();
        for (int index : indexes) out << " " << index;
        out << "\n";
    } else if (move.action == Quackle::Move::Pass) {
        out << "PASS\n";
    } else {
        throw std::runtime_error("Unsupported engine move");
    }
}

// Returns false at end of input.
void writeAllPlacements(std::ostream& out, Quackle::DataManager& data,
                        const Quackle::Board& board, const Quackle::MoveList& moves) {
    auto* alphabet = data.alphabetParameters();
    std::ostringstream lines;
    int count = 0;
    for (const auto& move : moves) {
        if (move.action != Quackle::Move::Place) continue;
        std::string word, blanks;
        int offset = 0;
        for (auto letter : move.tiles()) {
            int row = move.startrow + (move.horizontal ? 0 : offset);
            int col = move.startcol + (move.horizontal ? offset : 0);
            Quackle::Letter actual = letter;
            bool blank = false;
            if (Quackle::Move::isAlreadyOnBoard(letter)) {
                actual = alphabet->clearBlankness(board.letter(row, col));
            } else {
                blank = alphabet->isBlankLetter(letter);
                actual = alphabet->clearBlankness(letter);
                if (blank) blanks += (blanks.empty() ? "" : ",") + std::to_string(offset);
            }
            auto decoded = alphabet->userVisible(actual);
            if (decoded.size() != 1) throw std::runtime_error("Non-English engine tile");
            word += decoded;
            ++offset;
        }
        lines << move.startrow << " " << move.startcol << " " << (move.horizontal ? 0 : 1) << " "
              << word << " " << (blanks.empty() ? "-" : blanks) << " " << move.score << "\n";
        ++count;
    }
    out << "MOVES " << count << "\n" << lines.str();
}

// RackZero's heuristic leave value (rackzero.search.leave_values) of kept tiles.
double heuristicLeave(const int kept[27]) {
    static const int points[27] = {1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10,
                                   1, 1, 1, 1, 4, 4, 8, 4, 10, 0};
    int vowels = kept[0] + kept[4] + kept[8] + kept[14] + kept[20], letters = 0, dup = 0;
    double value = 5.0 * kept[26] + 2.0 * kept[18];
    for (int i = 0; i < 27; ++i) value -= 0.5 * kept[i] * points[i];
    for (int i = 0; i < 26; ++i) { letters += kept[i]; dup += std::max(kept[i] - 1, 0); }
    return value - std::abs(vowels - (letters - vowels)) - dup;
}

int tileIndex(char c) { return c == '?' ? 26 : c - 'A'; }

void writeShortlist(std::ostream& out, Quackle::DataManager& data, const Quackle::Board& board,
                    const Quackle::MoveList& all, const std::string& rackText, int bagSize,
                    int limit, bool mixed) {
    auto* alphabet = data.alphabetParameters();
    int rack[27] = {0};
    for (char c : rackText) ++rack[tileIndex(c)];
    struct Candidate { int kind; std::string line; int score; double equity; std::string key; int exchangeSize; };
    std::vector<Candidate> moves;
    for (const auto& move : all) {
        if (move.action != Quackle::Move::Place) continue;
        std::ostringstream one;
        Quackle::MoveList single;
        single.push_back(move);
        writeAllPlacements(one, data, board, single);
        std::string text = one.str();
        std::string line = text.substr(text.find('\n') + 1);
        if (!line.empty() && line.back() == '\n') line.pop_back();
        int kept[27];
        std::copy(rack, rack + 27, kept);
        int offset = 0;
        std::string tiles;
        for (auto letter : move.tiles()) {
            int row = move.startrow + (move.horizontal ? 0 : offset);
            int col = move.startcol + (move.horizontal ? offset : 0);
            ++offset;
            if (Quackle::Move::isAlreadyOnBoard(letter)) { tiles += '.'; continue; }
            bool blank = alphabet->isBlankLetter(letter);
            auto decoded = alphabet->userVisible(alphabet->clearBlankness(letter));
            --kept[blank ? 26 : tileIndex(decoded[0])];
            tiles += blank ? static_cast<char>(std::tolower(decoded[0])) : decoded[0];
            (void)row; (void)col;
        }
        char key[64];
        std::snprintf(key, sizeof key, "%d %02d %02d ", move.horizontal ? 0 : 1, move.startrow, move.startcol);
        moves.push_back({0, line, move.score, move.score + heuristicLeave(kept), key + tiles, 0});
    }
    std::sort(moves.begin(), moves.end(), [](const Candidate& a, const Candidate& b) { return a.key < b.key; });
    if (bagSize >= 7) {   // every exchange, in the Python generator's order
        std::vector<int> present;
        for (int i = 0; i < 27; ++i) if (rack[i]) present.push_back(i);
        std::vector<int> amount(present.size(), 0);
        while (true) {
            std::string letters;
            int kept[27];
            std::copy(rack, rack + 27, kept);
            for (std::size_t t = 0; t < present.size(); ++t)
                for (int n = 0; n < amount[t]; ++n) {
                    letters += present[t] == 26 ? '?' : static_cast<char>('A' + present[t]);
                    --kept[present[t]];
                }
            if (!letters.empty())
                moves.push_back({1, "E " + letters, 0, heuristicLeave(kept), "", static_cast<int>(letters.size())});
            std::size_t t = present.size();
            while (t > 0 && amount[t - 1] == rack[present[t - 1]]) amount[--t] = 0;
            if (t == 0) break;
            ++amount[t - 1];
        }
    }
    moves.push_back({2, "P", 0, heuristicLeave(rack), "", 0});
    std::vector<int> keep;
    int n = static_cast<int>(moves.size());
    if (n <= limit) {
        for (int i = 0; i < n; ++i) keep.push_back(i);
    } else {
        std::vector<int> order(n);
        for (int i = 0; i < n; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return moves[a].score > moves[b].score; });
        keep.assign(order.begin(), order.begin() + (mixed ? limit / 2 : limit));
        if (mixed) {
            std::vector<int> byEquity(n);
            for (int i = 0; i < n; ++i) byEquity[i] = i;
            std::stable_sort(byEquity.begin(), byEquity.end(),
                             [&](int a, int b) { return moves[a].equity > moves[b].equity; });
            std::vector<bool> chosen(n, false);
            for (int i : keep) chosen[i] = true;
            for (int i : byEquity) {
                if (static_cast<int>(keep.size()) >= limit) break;
                if (!chosen[i]) { keep.push_back(i); chosen[i] = true; }
            }
        }
        std::vector<int> mandatory;
        int largest = -1;
        for (int i = 0; i < n; ++i) {
            if (moves[i].kind == 2) mandatory.push_back(i);
            if (moves[i].kind == 1 && (largest < 0 || moves[i].exchangeSize > moves[largest].exchangeSize)) largest = i;
        }
        if (largest >= 0) mandatory.push_back(largest);
        auto isMandatory = [&](int i) { return std::find(mandatory.begin(), mandatory.end(), i) != mandatory.end(); };
        for (int m : mandatory) {
            if (std::find(keep.begin(), keep.end(), m) != keep.end()) continue;
            for (int k = static_cast<int>(keep.size()) - 1; k >= 0; --k)
                if (!isMandatory(keep[k])) { keep[k] = m; break; }
        }
        std::sort(keep.begin(), keep.end());
    }
    out << "MOVES " << keep.size() << "\n";
    for (int i : keep) out << moves[i].line << "\n";
}

bool solve(std::istream& in, std::ostream& out, Quackle::DataManager& data, int top,
           int simSeconds, bool movegen) {
    std::string cells, rackText, unseenText;
    int bagSize, ownScore = 0, oppScore = 0;
    if (!(in >> cells)) return false;
    if (!(in >> rackText >> bagSize) || cells.size() != 225
        || rackText.empty() || rackText.size() > 7 || bagSize < 0 || bagSize > 100)
        throw std::runtime_error("Invalid position");
    int limit = 0;
    std::string shortlistMode;
    if (movegen && (in >> limit)) {
        if (!(in >> shortlistMode) || limit < 3 || (shortlistMode != "score" && shortlistMode != "mixed"))
            throw std::runtime_error("Shortlist requests need <limit >= 3> <score|mixed>");
    }
    if (simSeconds > 0) {
        if (!(in >> unseenText >> ownScore >> oppScore))
            throw std::runtime_error("Sim requests need unseen tiles and both scores");
        if (unseenText == "-") unseenText.clear();
        for (char c : unseenText)
            if (c != '?' && !(c >= 'A' && c <= 'Z'))
                throw std::runtime_error("Invalid unseen letter");
        int oppSize = static_cast<int>(unseenText.size()) - bagSize;
        if (oppSize < 0 || oppSize > 7) throw std::runtime_error("Unseen tiles do not match bag size");
    }
    for (char c : cells)
        if (c != '.' && !(c >= 'A' && c <= 'Z') && !(c >= 'a' && c <= 'z'))
            throw std::runtime_error("Invalid board letter");
    for (char c : rackText)
        if (c != '?' && !(c >= 'A' && c <= 'Z'))
            throw std::runtime_error("Invalid rack letter");

    auto* alphabet = data.alphabetParameters();
    Quackle::Board board;
    board.prepareEmptyBoard();
    for (int i = 0; i < 225; ++i) {
        if (cells[i] == '.') continue;
        board.makeMove(Quackle::Move::createPlaceMove(
            i / 15, i % 15, true, alphabet->encode(std::string(1, cells[i]))));
    }
    Quackle::PlayerList players;
    players.push_back(Quackle::Player("Agent", Quackle::Player::ComputerPlayerType, 1));
    players.push_back(Quackle::Player("Unknown", Quackle::Player::HumanPlayerType, 2));
    players[0].setScore(ownScore);
    players[1].setScore(oppScore);
    Quackle::GamePosition position(players);
    // Quackle copies pregame positions with no current player until the first increment.
    position.incrementTurn();
    if (!position.setCurrentPlayer(1)) throw std::runtime_error("Cannot set player");
    position.setBoard(board);
    position.setCurrentPlayerRack(Quackle::Rack(alphabet->encode(rackText)), false);
    if (simSeconds > 0) {
        // The real unseen tiles: the opponent's rack gets the right number of them
        // (the simulator re-deals it from all unseen tiles every iteration; with
        // the bag empty it is exact) and the bag the rest.
        std::size_t oppSize = unseenText.size() - static_cast<std::size_t>(bagSize);
        Quackle::Bag bag;
        bag.clear();
        // One tile at a time: encode() returns a fixed-capacity LetterString
        // (sized for racks and words) that silently truncates a whole bag.
        for (std::size_t i = oppSize; i < unseenText.size(); ++i)
            bag.toss(alphabet->encode(unseenText.substr(i, 1)));
        if (static_cast<int>(bag.size()) != bagSize) throw std::runtime_error("Bag encoding failed");
        // setOppRack throws the opponent's previous rack (dealt when the position
        // was created) back into the bag, so the bag is set afterwards.
        position.setOppRack(Quackle::Rack(alphabet->encode(unseenText.substr(0, oppSize))), false);
        position.setBag(bag);
        if (static_cast<int>(position.unseenBag().size()) != static_cast<int>(unseenText.size()))
            throw std::runtime_error("Unseen tiles do not match after setup");
        position.ensureBoardIsPreparedForAnalysis();
        Quackle::SmartBogowin player;
        Quackle::ComputerParameters parameters = player.parameters();
        parameters.secondsPerTurn = simSeconds;
        player.setParameters(parameters);
        player.setThreadCount(1, Quackle::ThreadQoS::Balanced);
        if (std::getenv("QUACKLE_BRIDGE_DEBUG"))
            std::cerr << "SETUP bag " << position.bag().size() << " opp rack "
                      << position.oppRack().tiles().size() << " unseen " << position.unseenBag().size() << std::endl;
        player.setPosition(position);
        if (std::getenv("QUACKLE_BRIDGE_DEBUG"))
            std::cerr << "AFTER setPosition bag " << player.currentPosition().bag().size()
                      << " unseen " << player.currentPosition().unseenBag().size() << std::endl;
        // The player prints its analysis to std::cout, which carries our protocol.
        std::ostringstream discard;
        auto* saved = std::cout.rdbuf(discard.rdbuf());
        Quackle::Move move;
        try {
            move = player.move();
        } catch (...) {
            std::cout.rdbuf(saved);
            throw;
        }
        std::cout.rdbuf(saved);
        if (std::getenv("QUACKLE_BRIDGE_DEBUG")) {
            std::cerr << "POSITION\n" << player.currentPosition() << "\nSPREAD "
                      << player.currentPosition().spread() << " BAG "
                      << player.currentPosition().bag().size() << " UNSEEN "
                      << player.currentPosition().unseenBag().size() << "\nOUTPUT\n"
                      << discard.str().substr(0, 3000) << "\nCHOSEN " << move << " win "
                      << move.win << " equity " << move.equity << std::endl;
        }
        if (!std::isfinite(move.equity)) move.equity = 0;
        // Quackle's endgame player passes by "exchanging"; with fewer than 7
        // tiles in the bag an exchange is illegal, so report it as the pass it is.
        if (move.action == Quackle::Move::Exchange && bagSize < 7) {
            double equity = move.equity;
            move = Quackle::Move::createPassMove();
            move.equity = equity;
        }
        std::ostringstream answer;
        answer << "MOVES 1\nEQUITY " << move.equity << "\n";
        writeMove(answer, data, move, rackText);
        out << answer.str();
        return true;
    }
    Quackle::Bag bag;
    bag.clear();
    // Static evaluation needs only bag size, never actual hidden bag contents.
    bag.toss(Quackle::LongLetterString(bagSize, QUACKLE_BLANK_MARK));
    position.setBag(bag);
    position.ensureBoardIsPreparedForAnalysis();
    Quackle::Generator generator(position);
    if (movegen) {
        generator.kibitz(1000000, Quackle::Generator::CannotExchange);
        if (limit > 0)
            writeShortlist(out, data, position.board(), generator.kibitzList(), rackText, bagSize,
                           limit, shortlistMode == "mixed");
        else
            writeAllPlacements(out, data, position.board(), generator.kibitzList());
        return true;
    }
    generator.kibitz(std::max(1, top), bagSize < 7 ? Quackle::Generator::CannotExchange : 0);
    const auto& moves = generator.kibitzList();
    if (moves.empty()) throw std::runtime_error("Engine returned no moves");
    std::ostringstream answer;
    if (top > 0) {
        std::size_t count = std::min<std::size_t>(moves.size(), static_cast<std::size_t>(top));
        answer << "MOVES " << count << "\n";
        for (std::size_t i = 0; i < count; ++i) {
            answer << "EQUITY " << moves[i].equity << "\n";
            writeMove(answer, data, moves[i], rackText);
        }
    } else {
        writeMove(answer, data, moves.at(0), rackText);
    }
    out << answer.str();
    return true;
}


// ---------------------------------------------------------------------------
// Endgame solver (bag empty, both racks known): negamax alpha-beta over
// RackZero's rules (going out: + 2x the opponent's rack points; six scoreless
// turns: each side loses its own rack points), iterative deepening with a node
// budget. Each node searches its `width` best placements by an ordering key
// (score, plus the out bonus, plus 2 per tile played) and the pass; at the depth
// limit both sides play their highest-key placement to the end (greedy).
// Request: SOLVE <cells> <mover rack> <opponent rack|-> <scoreless turns> <width> <depth> <nodes>
// Answer: "BEST <value> <depth reached> <nodes>" and the best move as one
// --movegen line (or "P"); value = final spread change from now, mover's view.
struct EgState {
    Quackle::Board board;
    Quackle::Rack rack[2];
    int toMove;
    int scoreless;
};

struct EgSolver {
    Quackle::DataManager& data;
    Quackle::GamePosition base;
    int width = 12;
    long nodes = 0, budget = 0;
    bool aborted = false;
    long greedyCalls = 0, truncations = 0;   // per iteration: zero = this depth was exact

    struct Child { Quackle::Move move; double key; bool out; };
    struct Entry { int depth; double value; int flag; int bestIdx; };   // flag 0 exact 1 lower 2 upper
    std::unordered_map<std::string, std::vector<Child>> moveCache;
    std::unordered_map<std::string, Entry> table;

    static std::string rackKey(const Quackle::Rack& rack) {
        const auto& t = rack.tiles();
        std::string k(t.begin(), t.end());
        std::sort(k.begin(), k.end());
        return k;
    }
    static std::string boardKey(const Quackle::Board& board) {
        std::string k(225, '\0');
        for (int r = 0; r < 15; ++r)
            for (int c = 0; c < 15; ++c) k[r * 15 + c] = static_cast<char>(board.letter(r, c));
        return k;
    }
    std::string stateKey(const EgState& st) {
        return boardKey(st.board) + rackKey(st.rack[0]) + '|' + rackKey(st.rack[1])
               + static_cast<char>('0' + st.toMove) + static_cast<char>('0' + st.scoreless);
    }

    const std::vector<Child>& children(const EgState& st) {
        std::string key = boardKey(st.board) + rackKey(st.rack[st.toMove]) + '|'
                          + rackKey(st.rack[1 - st.toMove]);
        auto found = moveCache.find(key);
        if (found != moveCache.end()) return found->second;
        Quackle::GamePosition pos(base);
        pos.setBoard(st.board);
        pos.setCurrentPlayerRack(st.rack[st.toMove], false);
        Quackle::Generator gen(pos);
        gen.kibitz(1000000, Quackle::Generator::CannotExchange);
        std::vector<Child> list;
        int oppPoints = st.rack[1 - st.toMove].score();
        int size = static_cast<int>(st.rack[st.toMove].tiles().size());
        for (const auto& move : gen.kibitzList()) {
            if (move.action != Quackle::Move::Place) continue;
            int used = static_cast<int>(move.usedTiles().size());
            bool out = used == size;
            list.push_back({move, move.score + (out ? 2.0 * oppPoints : 0.0) + 2.0 * used, out});
        }
        std::stable_sort(list.begin(), list.end(), [](const Child& a, const Child& b) { return a.key > b.key; });
        return moveCache.emplace(key, std::move(list)).first->second;
    }

    EgState play(const EgState& st, const Quackle::Move& move) {
        EgState next = st;
        Quackle::GamePosition pos(base);
        pos.setBoard(st.board);
        pos.setCurrentPlayerRack(st.rack[st.toMove], false);
        Quackle::Generator gen(pos);
        gen.makeMove(move, true);
        next.board = gen.position().board();
        next.rack[st.toMove] = st.rack[st.toMove] - move;
        next.scoreless = move.score == 0 ? st.scoreless + 1 : 0;
        next.toMove = 1 - st.toMove;
        return next;
    }

    // Value for the side to move of a non-terminal state: both sides play their
    // highest-key placement to the end.
    double greedy(EgState st) {
        ++greedyCalls;
        double total = 0, sign = 1;
        for (int ply = 0; ply < 40; ++ply) {
            ++nodes;
            int mine = st.rack[st.toMove].score(), theirs = st.rack[1 - st.toMove].score();
            const auto& list = children(st);
            if (list.empty() || st.scoreless + 1 >= 6) {   // pass (or forced end)
                if (st.scoreless + 1 >= 6) return total + sign * (theirs - mine);
                st.scoreless += 1; st.toMove = 1 - st.toMove; sign = -sign; continue;
            }
            const Child best = list.front();
            if (best.out) return total + sign * (best.move.score + 2.0 * theirs);
            total += sign * best.move.score;
            st = play(st, best.move);
            if (st.scoreless >= 6)
                return total + sign * (st.rack[st.toMove].score() - st.rack[1 - st.toMove].score());
            sign = -sign;
        }
        return total;
    }

    double search(const EgState& st, int depth, double alpha, double beta, Quackle::Move* bestOut) {
        ++nodes;
        if (budget > 0 && nodes > budget) aborted = true;
        int mine = st.rack[st.toMove].score(), theirs = st.rack[1 - st.toMove].score();
        if (aborted) return 0;
        if (depth == 0) return greedy(st);
        std::string key = stateKey(st);
        int hint = -2;
        double origAlpha = alpha;
        auto entry = table.find(key);
        if (entry != table.end()) {
            hint = entry->second.bestIdx;
            if (!bestOut && entry->second.depth >= depth) {
                const Entry& e = entry->second;
                if (e.flag == 0) return e.value;
                if (e.flag == 1) alpha = std::max(alpha, e.value);
                if (e.flag == 2) beta = std::min(beta, e.value);
                if (alpha >= beta) return e.value;
            }
        }
        const auto& all = children(st);
        // order: the table's best first, then every out-play, then by key, capped at width
        std::vector<int> order;
        int n = static_cast<int>(all.size());
        if (hint >= 0 && hint < n) order.push_back(hint);
        for (int i = 0; i < n; ++i) if (all[i].out && i != hint) order.push_back(i);
        int outs = static_cast<int>(order.size());
        for (int i = 0; i < n; ++i) {
            if (all[i].out || i == hint) continue;
            if (static_cast<int>(order.size()) >= std::max(width, outs)) { ++truncations; break; }
            order.push_back(i);
        }
        std::vector<int> tries = order;
        tries.push_back(-1);   // the pass
        if (hint == -1) { tries.pop_back(); tries.insert(tries.begin(), -1); }
        double best = -1e9;
        int bestIdx = -1;
        for (int idx : tries) {
            double value;
            double a = std::max(alpha, best);
            if (idx == -1) {
                if (st.scoreless + 1 >= 6) {
                    value = theirs - mine;
                } else {
                    EgState next = st;
                    next.scoreless += 1;
                    next.toMove = 1 - st.toMove;
                    value = -search(next, depth - 1, -beta, -a, nullptr);
                }
            } else {
                const Child c = all[idx];
                if (c.out) {
                    value = c.move.score + 2.0 * theirs;
                } else {
                    EgState next = play(st, c.move);
                    if (next.scoreless >= 6)   // only a zero-score placement can get here
                        value = c.move.score - next.rack[st.toMove].score() + theirs;
                    else
                        value = c.move.score - search(next, depth - 1, -beta, -a, nullptr);
                }
            }
            if (aborted) return 0;
            if (value > best) { best = value; bestIdx = idx; }
            if (best >= beta) break;
        }
        int flag = best <= origAlpha ? 2 : (best >= beta ? 1 : 0);
        table[key] = {depth, best, flag, bestIdx};
        if (bestOut) *bestOut = bestIdx == -1 ? Quackle::Move::createPassMove() : all[bestIdx].move;
        return best;
    }
};

void solveEndgame(std::istream& in, std::ostream& out, Quackle::DataManager& data) {
    std::string cells, mover, opp;
    int scoreless, width, depth;
    long budget;
    if (!(in >> cells >> mover >> opp >> scoreless >> width >> depth >> budget) || cells.size() != 225
        || mover.empty() || mover.size() > 7 || width < 1 || depth < 1 || scoreless < 0 || scoreless > 5)
        throw std::runtime_error("SOLVE needs <cells> <rack> <opp rack|-> <scoreless> <width> <depth> <nodes>");
    if (opp == "-") opp.clear();
    auto* alphabet = data.alphabetParameters();
    Quackle::Board board;
    board.prepareEmptyBoard();
    for (int i = 0; i < 225; ++i) {
        if (cells[i] == '.') continue;
        board.makeMove(Quackle::Move::createPlaceMove(
            i / 15, i % 15, true, alphabet->encode(std::string(1, cells[i]))));
    }
    Quackle::PlayerList players;
    players.push_back(Quackle::Player("A", Quackle::Player::ComputerPlayerType, 1));
    players.push_back(Quackle::Player("B", Quackle::Player::HumanPlayerType, 2));
    Quackle::GamePosition position(players);
    position.incrementTurn();
    if (!position.setCurrentPlayer(1)) throw std::runtime_error("Cannot set player");
    position.setBoard(board);
    Quackle::Bag bag;
    bag.clear();
    position.setBag(bag);
    position.setCurrentPlayerRack(Quackle::Rack(alphabet->encode(mover)), false);
    position.ensureBoardIsPreparedForAnalysis();
    EgSolver solver{data, position};
    solver.width = width;
    EgState root;
    root.board = position.board();
    root.rack[0] = Quackle::Rack(alphabet->encode(mover));
    root.rack[1] = Quackle::Rack(opp.empty() ? Quackle::LetterString() : alphabet->encode(opp));
    root.toMove = 0;
    root.scoreless = scoreless;
    Quackle::Move best = Quackle::Move::createPassMove();
    double value = 0;
    int reached = 0;
    bool exact = false;
    for (int d = 1; d <= depth; ++d) {
        solver.budget = d == 1 ? 0 : budget;   // depth 1 always completes
        solver.aborted = false;
        solver.greedyCalls = solver.truncations = 0;
        Quackle::Move move;
        double v = solver.search(root, d, -1e9, 1e9, &move);
        if (solver.aborted) break;
        best = move; value = v; reached = d;
        // no horizon and no pruned width anywhere: the true minimax value
        if (solver.greedyCalls == 0 && solver.truncations == 0) { exact = true; break; }
    }
    out << "BEST " << value << " " << reached << " " << solver.nodes << " " << (exact ? 1 : 0) << "\n";
    if (best.action == Quackle::Move::Place) {
        Quackle::MoveList single;
        single.push_back(best);
        std::ostringstream one;
        writeAllPlacements(one, data, root.board, single);
        std::string text = one.str();
        out << text.substr(text.find('\n') + 1);
    } else {
        out << "P\n";
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    std::string lexicon = "target/quackle/demo.dawg";
    int top = 0, simSeconds = 0;
    bool serve = false, movegen = false;
    try {
        bool lexiconGiven = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--serve") {
                serve = true;
            } else if (arg == "--top") {
                if (i + 1 >= argc) throw std::runtime_error("--top needs a count");
                top = std::atoi(argv[++i]);
                if (top < 1 || top > 1000) throw std::runtime_error("--top must be 1..1000");
            } else if (arg == "--movegen") {
                movegen = true;
            } else if (arg == "--sim") {
                if (i + 1 >= argc) throw std::runtime_error("--sim needs seconds per turn");
                simSeconds = std::atoi(argv[++i]);
                if (simSeconds < 1 || simSeconds > 600) throw std::runtime_error("--sim must be 1..600");
            } else if (!lexiconGiven && arg.rfind("--", 0) != 0) {
                lexicon = arg;
                lexiconGiven = true;
            } else {
                throw std::runtime_error("Expected [lexicon] [--top N] [--sim SECONDS] [--movegen] [--serve]");
            }
        }
        Quackle::DataManager data;
        setup(data, lexicon);
        if (!serve) {
            if (!solve(std::cin, std::cout, data, top, simSeconds, movegen)) throw std::runtime_error("Invalid position");
            return 0;
        }
        std::string line, request;
        // One request per line: "<cells> <rack> <bag>".
        while (std::getline(std::cin, line)) {
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            std::istringstream in(line);
            try {
                if (line.rfind("SOLVE ", 0) == 0) {
                    std::string tag;
                    in >> tag;
                    solveEndgame(in, std::cout, data);
                } else
                solve(in, std::cout, data, top, simSeconds, movegen);
            } catch (const std::exception& error) {
                std::cout << "ERROR " << error.what() << "\n";
            }
            std::cout << "END" << std::endl;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
