from driving_lab.build import main

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--reuse-recorded', action='store_true')
    main(parser.parse_args().reuse_recorded)
