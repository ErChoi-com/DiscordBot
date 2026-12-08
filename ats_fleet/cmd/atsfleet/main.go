// Command atsfleet scrapes one ATS platform's company fleet for the job bot.
//
//	atsfleet scrape                  read a Request on stdin, stream JSONL rows
//	atsfleet commit -data-dir D -platform P -run-id R
//	                                 persist a run's validators once its rows
//	                                 are in the archive
//	atsfleet platforms               print the platforms this binary scrapes
//	atsfleet constants               print the settings copied from Python
//
// The protocol is documented in fleet/fanout.go and ats_fleet/README.md.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"sort"

	"jobbot/atsfleet/fleet"
)

const protocolVersion = 1

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: atsfleet scrape|commit|platforms|constants|version")
		os.Exit(2)
	}
	switch os.Args[1] {
	case "scrape":
		os.Exit(scrape())
	case "commit":
		os.Exit(commit(os.Args[2:]))
	case "platforms":
		names := make([]string, 0, len(fleet.Ported))
		for name := range fleet.Ported {
			names = append(names, name)
		}
		sort.Strings(names)
		json.NewEncoder(os.Stdout).Encode(names)
	case "constants":
		json.NewEncoder(os.Stdout).Encode(fleet.SharedConstants())
	case "version":
		fmt.Printf("{\"protocol\": %d}\n", protocolVersion)
	default:
		fmt.Fprintln(os.Stderr, "unknown command:", os.Args[1])
		os.Exit(2)
	}
}

func scrape() int {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	var req fleet.Request
	dec := json.NewDecoder(in)
	if err := dec.Decode(&req); err != nil {
		fmt.Fprintln(os.Stderr, "[ats-fleet] bad request:", err)
		return 2
	}
	out := bufio.NewWriterSize(os.Stdout, 1<<20)
	defer out.Flush()
	emit := fleet.NewEmitter(flushingWriter{out})

	scraper, ok := fleet.Ported[req.Platform]
	if !ok {
		emit.Summary(fleet.Summary{Platform: req.Platform, RunID: req.RunID,
			Error: "platform not ported: " + req.Platform})
		return 3
	}
	if req.DataDir == "" {
		emit.Summary(fleet.Summary{Platform: req.Platform, RunID: req.RunID, Error: "data_dir is required"})
		return 2
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	logf := func(format string, args ...any) { fmt.Fprintf(os.Stderr, format+"\n", args...) }
	run := fleet.NewRun(ctx, req.Platform, &req, logf)
	sum := fleet.Scrape(run, &req, scraper, emit)
	if err := emit.Summary(sum); err != nil {
		return 1
	}
	return 0
}

// flushingWriter flushes after every protocol line, so Python sees each chunk
// as it is produced rather than when the buffer fills.
type flushingWriter struct{ w *bufio.Writer }

func (f flushingWriter) Write(p []byte) (int, error) {
	n, err := f.w.Write(p)
	if err != nil {
		return n, err
	}
	return n, f.w.Flush()
}

func commit(args []string) int {
	fs := flag.NewFlagSet("commit", flag.ContinueOnError)
	dataDir := fs.String("data-dir", "", "the bot's data directory")
	platform := fs.String("platform", "", "platform")
	runID := fs.String("run-id", "", "run id from the scrape summary")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *dataDir == "" || *platform == "" || *runID == "" {
		fmt.Fprintln(os.Stderr, "commit needs -data-dir, -platform and -run-id")
		return 2
	}
	n, err := fleet.CommitRun(*dataDir, *platform, *runID)
	if err != nil {
		fmt.Fprintln(os.Stderr, "[ats-fleet] commit failed:", err)
		fmt.Printf("{\"committed\": 0, \"error\": %q}\n", err.Error())
		return 1
	}
	fmt.Printf("{\"committed\": %d}\n", n)
	return 0
}
